#include <gtest/gtest.h>
#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "DataContext.h"
#include "DofMap.h"
#include "TopologyData.h"
#include "components/load_components.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "element/FormulationRegistry.h"
#include "element/c3d8r/C3D8RHyper53.h"
#include "load/LoadSystem.h"
#include "prepare/PrepareAnalysis.h"

namespace {
using Vector = Eigen::Matrix<double, 24, 1>;
using Matrix = Eigen::Matrix<double, 24, 24>;
constexpr std::array<double, 24> cube = {
    0,0,0, 1,0,0, 1,1,0, 0,1,0, 0,0,1, 1,0,1, 1,1,1, 0,1,1};

// 面压算子只消费已准备的离散问题 (SolvePlan::surface_pressures)，因此本夹具
// 在首次求值前准备一次；载荷变化后重新准备。
template<int Nodes>
struct PressureFixture {
    using Force = Eigen::Matrix<double, 3*Nodes, 1>;
    DataContext data;
    std::vector<entt::entity> nodes;
    bool prepared = false;

    explicit PressureFixture(const std::array<double, 3*Nodes>& x = cube) {
        auto& registry = data.registry;
        for (int a = 0; a < Nodes; ++a) {
            auto node = registry.create();
            nodes.push_back(node);
            registry.emplace<Component::Position>(node, x[3*a], x[3*a+1], x[3*a+2]);
        }
        auto element = registry.create();
        registry.emplace<Component::ElementUid>(element, 1);
        registry.emplace<Component::ElementType>(element, Nodes == 20 ? 320 : 308);
        registry.emplace<Component::Connectivity>(element, nodes);
        registry.emplace<Component::ElementFormulation>(
            element, Component::ElementFormulation{
                         Nodes == 20 ? "C3D20" : "C3D8", Nodes == 20 ? 27 : 8, "tests/load/surface_pressure_tangent_test.cpp"});

        const entt::entity material = registry.create();
        registry.emplace<Component::MaterialID>(material, 1);
        registry.emplace<Component::MaterialModel>(
            material, Component::MaterialModel{"IsotropicElastic"});
        registry.emplace<Component::LinearElasticParams>(
            material, Component::LinearElasticParams{1.0, 1.0, 0.3});

        auto topology = std::make_unique<TopologyData>();
        topology->element_uid_to_material_map.assign(2, entt::null);
        topology->element_uid_to_material_map[1] = material;
        registry.ctx().emplace<std::unique_ptr<TopologyData>>(std::move(topology));
    }

    void add(double p, std::vector<std::pair<int,int>> faces) {
        auto& registry = data.registry;
        auto& load = registry.emplace<Component::SurfacePressureLoad>(registry.create());
        load.value = p;
        load.faces = std::move(faces);
        prepared = false;
    }

    void prepare_if_needed() {
        if (prepared) return;
        const prepare::Result result =
            prepare::prepare(data, formulation::AnalysisKind::LinearStatic);
        EXPECT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());
        prepared = true;
        // 自由度编号对面压算子无关紧要; 固定为节点顺序 (3*a + d)，与本文件其余
        // 按节点顺序书写的向量保持一致。
        auto& dof_map = data.registry.ctx().get<DofMap>();
        for (int a = 0; a < Nodes; ++a) {
            dof_map.node_to_dof_index[static_cast<std::uint32_t>(entt::to_entity(nodes[a]))] =
                3 * a;
        }
        dof_map.num_total_dofs = 3*Nodes;
    }

    Force forces(const double* u, std::vector<Eigen::Triplet<double>>* d = nullptr,
                  double t = 1., double end = 0.) {
        prepare_if_needed();
        auto& registry = data.registry;
        LoadSystem::reset_external_forces(registry);
        LoadSystem::apply_surface_pressures(registry, t, u, end, d);
        Force f = Force::Zero();
        for (int a = 0; a < Nodes; ++a) {
            if (const auto* v = registry.try_get<Component::ExternalForce>(nodes[a]))
                f.template segment<3>(3*a) << v->fx, v->fy, v->fz;
        }
        return f;
    }
};

using PressureHex = PressureFixture<8>;

Matrix dense(const std::vector<Eigen::Triplet<double>>& triplets) {
    Eigen::SparseMatrix<double> sparse(24,24);
    sparse.setFromTriplets(triplets.begin(), triplets.end());
    return Matrix(sparse);
}

template<int Nodes>
void checkPressureDerivative(std::array<double, 3*Nodes> x) {
    constexpr int n = 3*Nodes;
    using Displacement = Eigen::Matrix<double, n, 1>;
    using Tangent = Eigen::Matrix<double, n, n>;
    Displacement u;
    for (int i = 0; i < n; ++i) {
        x[i] += .07 * std::sin(1.3*i);
        u[i] = .09 * std::cos(.8*i);
    }
    for (int face = 1; face <= 6; ++face) {
        SCOPED_TRACE(face);
        PressureFixture<Nodes> model(x);
        model.add(-2.3, {{1,face}});
        std::vector<Eigen::Triplet<double>> triplets;
        model.forces(u.data(), &triplets, .3, 1.2);
        Tangent derivative = Tangent::Zero();
        for (const auto& entry : triplets)
            derivative(entry.row(), entry.col()) += entry.value();
        Tangent fd;
        for (int j = 0; j < n; ++j) {
            Displacement plus = u, minus = u;
            plus[j] += 1e-7;
            minus[j] -= 1e-7;
            const Displacement fp = model.forces(plus.data(), nullptr, .3, 1.2);
            const Displacement fm = model.forces(minus.data(), nullptr, .3, 1.2);
            fd.col(j) = (fp-fm)/2e-7;
        }
        // An open face distinguishes the full derivative from its symmetric part.
        EXPECT_GT((fd-fd.transpose()).norm(), 1e-3);
        EXPECT_LT((derivative-fd).cwiseAbs().maxCoeff(), 1e-7);
        for (int axis = 0; axis < 3; ++axis) {
            Displacement translation = Displacement::Zero();
            for (int a = 0; a < Nodes; ++a) translation[3*a+axis] = 1.;
            EXPECT_LT((derivative*translation).norm(), 1e-12);
        }
    }
}

TEST(SurfacePressureTangent, AllFacesMatchFullFiniteDifferenceOnDistortedHex) {
    checkPressureDerivative<8>(cube);
}

TEST(SurfacePressureTangent, C3D20AllFacesMatchFullFiniteDifference) {
    checkPressureDerivative<20>({
        0,0,0, 1,0,0, 1,1,0, 0,1,0, 0,0,1, 1,0,1, 1,1,1, 0,1,1,
        .5,0,0, 1,.5,0, .5,1,0, 0,.5,0, .5,0,1, 1,.5,1, .5,1,1, 0,.5,1,
        0,0,.5, 1,0,.5, 1,1,.5, 0,1,.5});
}

TEST(SurfacePressureTangent, PositivePressureActsInwardOnEveryCubeFace) {
    const std::array<Eigen::Vector3d,6> expected = {
        Eigen::Vector3d(0,0,1), Eigen::Vector3d(0,0,-1),
        Eigen::Vector3d(0,1,0), Eigen::Vector3d(-1,0,0),
        Eigen::Vector3d(0,-1,0), Eigen::Vector3d(1,0,0)};
    const Vector u = Vector::Zero();
    for (int face = 1; face <= 6; ++face) {
        PressureHex model;
        model.add(2., {{1,face}});
        const Vector f = model.forces(u.data(), nullptr, .5, 2.);
        Eigen::Vector3d total = Eigen::Vector3d::Zero();
        int loaded = 0;
        for (int a = 0; a < 8; ++a) {
            total += f.segment<3>(3*a);
            if (f.segment<3>(3*a).norm() > 0.) {
                ++loaded;
                EXPECT_LT((f.segment<3>(3*a)-.125*expected[face-1]).norm(), 1e-13);
            }
        }
        EXPECT_EQ(loaded,4);
        EXPECT_LT((total-.5*expected[face-1]).norm(), 1e-13);
    }
}

TEST(SurfacePressureTangent, RepeatedFacesAndLoadsAccumulateAndReferenceHasNoDerivative) {
    PressureHex single, multiple;
    single.add(1., {{1,2},{1,4}});
    multiple.add(2., {{1,2},{1,4},{1,2},{1,4}});
    multiple.add(-1., {{1,2},{1,4}});
    Vector u;
    for (int i = 0; i < 24; ++i) u[i] = .03*std::sin(i);
    std::vector<Eigen::Triplet<double>> first, accumulated;
    const Vector f = single.forces(u.data(), &first);
    accumulated.emplace_back(0,0,7.);
    const Vector combined = multiple.forces(u.data(), &accumulated);
    Matrix sentinel = Matrix::Zero();
    sentinel(0,0) = 7.;
    EXPECT_LT((combined-3.*f).norm(), 1e-12);
    EXPECT_LT((dense(accumulated)-sentinel-3.*dense(first)).norm(), 1e-12);
    const auto count = accumulated.size();
    multiple.forces(nullptr, &accumulated);
    EXPECT_EQ(accumulated.size(),count);
}

TEST(SurfacePressureTangent, HydrostaticFollowerTangentRestoresPositiveFreeStiffness) {
    PressureHex model;
    model.add(1., {{1,2},{1,4},{1,5}});
    mat102_rpoly::Scalars material{};
    material.c10 = .457;
    material.d1 = .022;
    const double stretch = std::cbrt(1.-material.d1/2.);
    Vector u;
    std::vector<int> free;
    for (int i = 0; i < 24; ++i) {
        u[i] = (stretch-1.)*cube[i];
        if (cube[i] != 0.) free.push_back(i);
    }
    Component::C3D8LGState state;
    const auto response = c3d8r_hyper53::compute_c3d8r_hyper53_element(
        cube.data(), u.data(), u.data(), state, material, 1, true);
    std::vector<Eigen::Triplet<double>> triplets;
    model.forces(u.data(), &triplets);
    const Matrix derivative = dense(triplets);
    Eigen::MatrixXd internal(free.size(),free.size()), effective = internal;
    for (int i = 0; i < static_cast<int>(free.size()); ++i)
        for (int j = 0; j < static_cast<int>(free.size()); ++j) {
            internal(i,j) = response.ke[24*free[i]+free[j]];
            effective(i,j) = internal(i,j)-derivative(free[i],free[j]);
        }
    EXPECT_LT((effective-effective.transpose()).norm(), 1e-10);
    EXPECT_LT(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(internal).eigenvalues().minCoeff(), 0.);
    EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(effective).eigenvalues().minCoeff(), .1);
}
} // namespace
