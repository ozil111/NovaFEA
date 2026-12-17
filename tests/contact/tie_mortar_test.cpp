// tests/contact/tie_mortar_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Dual mortar S2S tie tests (Puso 2004):
//   1. Dual basis biorthogonality (Section 3.2, Eqs. 17-20)
//   2. Weight assembly: matched-grid identity (linear reproduction
//      degeneration), refined/offset non-matching grids vs an independent
//      reference implementation, coverage diagnostics (Section 2.2/3.3)
//   3. DOF elimination vs an independent Lagrange-multiplier saddle solve
//      on a hand-crafted SPD system (Eq. 25)
//   4. C3D8R two-block patch tests (tension/shear) with a refined slave
//      side: exact linear displacement field, interface force balance and
//      an independent saddle-point cross-check
//   5. Matched-grid tied model vs merged (conforming) model

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <random>
#include <tuple>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <entt/entt.hpp>

#include "contact/MortarGeometry.h"
#include "contact/TieMortar.h"
#include "contact/TieGapRuntime.h"
#include "DofMap.h"
#include "TieMortarData.h"
#include "s49_triangle28_fixture.h"
#include "s06_quad49_fixture.h"
#include "s06_q8_fixture.h"
#include "s48_t6_fixture.h"
#include "s42_general_quad_fixture.h"
#include "s51_equal_weight_fixture.h"
#include "s64_partial_fixture.h"
#include "s41_gap_fixture.h"
#include "components/mesh_components.h"
#include "element/c3d8r/C3D8RStiffnessMatrix.h"

namespace {

using mortar::Facet;
using mortar::Vec2;
using mortar::Vec3;
using tiemortar::TieFacet;
using tiemortar::TieRow;
using tiemortar::TieWeights;

constexpr int kQuad = 4;

// ---------------------------------------------------------------------------
// Facet helpers (z-plane rectangles, perimeter node order)
// ---------------------------------------------------------------------------

Facet rect_facet(double x0, double y0, double x1, double y1, double z) {
    Facet f;
    f.nnodes = kQuad;
    f.x[0] = Vec3(x0, y0, z);
    f.x[1] = Vec3(x1, y0, z);
    f.x[2] = Vec3(x1, y1, z);
    f.x[3] = Vec3(x0, y1, z);
    return f;
}

// Dense tensor-product Gauss (n x n) integral of f(xi, eta) over a facet's
// parent domain (used by the independent reference implementations below).
template <typename F>
double gauss_facet(const Facet& f, int n, F&& func) {
    // Legendre nodes/weights (n = 2 or 4 is enough here).
    static const double x2[] = {-0.5773502691896258, 0.5773502691896258};
    static const double w2[] = {1.0, 1.0};
    static const double x4[] = {-0.8611363115940526, -0.3399810435848563,
                                 0.3399810435848563, 0.8611363115940526};
    static const double w4[] = {0.3478548451374538, 0.6521451548625461,
                                0.6521451548625461, 0.3478548451374538};
    const double* gx = (n == 2) ? x2 : x4;
    const double* gw = (n == 2) ? w2 : w4;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const Vec2 xi(gx[i], gx[j]);
            double N[4];
            mortar::Vec2 dN[4];
            mortar::facet_shape(f, xi, N);
            mortar::facet_shape_grad(f, xi, dN);
            Vec3 t = Vec3::Zero();
            Vec3 s = Vec3::Zero();
            for (int a = 0; a < f.nnodes; ++a) {
                t += dN[a].x() * f.x[static_cast<size_t>(a)];
                s += dN[a].y() * f.x[static_cast<size_t>(a)];
            }
            sum += gw[i] * gw[j] * func(xi, N) * t.cross(s).norm();
        }
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Independent reference weight implementation (no clipping, no pallets, no
// Gauss-Radau): planar full-coverage interfaces only. For every slave facet
// the master coverage is the facet itself, so all integrals reduce to
// tensor-product Gauss over the slave facet's own domain.
// ---------------------------------------------------------------------------

struct RectDomain {
    double x0, y0, x1, y1, z;
};

// Master-side bilinear shape functions at a physical point of an axis-aligned
// rectangle (closed-form inverse map).
void rect_shape_at(const RectDomain& r, const Vec3& p, double N[4]) {
    const double xi = 2.0 * (p.x() - r.x0) / (r.x1 - r.x0) - 1.0;
    const double eta = 2.0 * (p.y() - r.y0) / (r.y1 - r.y0) - 1.0;
    N[0] = 0.25 * (1.0 - xi) * (1.0 - eta);
    N[1] = 0.25 * (1.0 + xi) * (1.0 - eta);
    N[2] = 0.25 * (1.0 + xi) * (1.0 + eta);
    N[3] = 0.25 * (1.0 - xi) * (1.0 + eta);
}

// Reference weights: slave facet list (with node ids), one master rectangle
// covering the slave domain completely.
std::map<int, std::map<int, double>> reference_weights(
    const std::vector<Facet>& slave_facets,
    const std::vector<std::array<int, 4>>& slave_nodes,
    const RectDomain& master_rect,
    const std::vector<int>& master_nodes) {
    std::map<int, std::map<int, double>> n1;
    std::map<int, std::map<int, double>> n2;
    for (size_t k = 0; k < slave_facets.size(); ++k) {
        Eigen::Matrix4d a;
        if (!tiemortar::build_dual_basis(slave_facets[k], a)) {
            continue;
        }
        const int nn = slave_facets[k].nnodes;
        // int N_C N_B over the facet (own domain, 4x4 Gauss).
        Eigen::Matrix4d m = Eigen::Matrix4d::Zero();
        for (int C = 0; C < nn; ++C) {
            for (int B = 0; B < nn; ++B) {
                m(C, B) = gauss_facet(slave_facets[k], 4, [&](const Vec2&, double N[4]) {
                    return N[C] * N[B];
                });
            }
        }
        // int N_C N^2_B over the facet (master shape via closed-form map).
        Eigen::Matrix<double, 4, 4> n2facet = Eigen::Matrix<double, 4, 4>::Zero();
        for (int C = 0; C < nn; ++C) {
            for (int B = 0; B < 4; ++B) {
                n2facet(C, B) = gauss_facet(slave_facets[k], 4,
                    [&](const Vec2& xi, double N[4]) {
                        Vec3 p = Vec3::Zero();
                        for (int i = 0; i < nn; ++i) {
                            p += N[i] * slave_facets[k].x[static_cast<size_t>(i)];
                        }
                        (void)xi;
                        double Nm[4];
                        rect_shape_at(master_rect, p, Nm);
                        return N[C] * Nm[B];
                    });
            }
        }
        for (int A = 0; A < nn; ++A) {
            const int sA = slave_nodes[k][static_cast<size_t>(A)];
            for (int B = 0; B < nn; ++B) {
                double v = 0.0;
                for (int C = 0; C < nn; ++C) {
                    v += a(A, C) * m(C, B);
                }
                n1[sA][slave_nodes[k][static_cast<size_t>(B)]] += v;
            }
            for (int B = 0; B < 4; ++B) {
                double v = 0.0;
                for (int C = 0; C < nn; ++C) {
                    v += a(A, C) * n2facet(C, B);
                }
                n2[sA][master_nodes[static_cast<size_t>(B)]] += v;
            }
        }
    }
    // Normalize (Eq. 22).
    std::map<int, std::map<int, double>> W;
    for (const auto& [s, cmap] : n2) {
        const double d = n1.at(s).at(s);
        for (const auto& [m, v] : cmap) {
            W[s][m] = v / d;
        }
    }
    return W;
}

// ---------------------------------------------------------------------------
// Independent Lagrange-multiplier saddle solve (dense)
// ---------------------------------------------------------------------------

struct SaddleResult {
    Eigen::VectorXd u;
    Eigen::VectorXd lambda;  // one entry per input row (0 for dropped rows)
};

SaddleResult solve_saddle(const Eigen::MatrixXd& K, const Eigen::VectorXd& F,
                          const std::vector<TieRow>& rows,
                          const std::vector<int>& prescribed_dofs,
                          const Eigen::VectorXd& prescribed_values) {
    const int ndof = static_cast<int>(K.rows());
    std::vector<char> is_pres(static_cast<size_t>(ndof), 0);
    Eigen::VectorXd up = Eigen::VectorXd::Zero(ndof);
    for (size_t i = 0; i < prescribed_dofs.size(); ++i) {
        is_pres[static_cast<size_t>(prescribed_dofs[i])] = 1;
        up[prescribed_dofs[i]] = prescribed_values[i];
    }
    std::vector<const TieRow*> kept;
    std::vector<int> kept_idx;
    for (size_t r = 0; r < rows.size(); ++r) {
        if (!is_pres[static_cast<size_t>(rows[r].slave)]) {
            kept.push_back(&rows[r]);
            kept_idx.push_back(static_cast<int>(r));
        }
    }
    std::vector<int> free_dofs;
    for (int d = 0; d < ndof; ++d) {
        if (!is_pres[static_cast<size_t>(d)]) {
            free_dofs.push_back(d);
        }
    }
    const int nf = static_cast<int>(free_dofs.size());
    const int nc = static_cast<int>(kept.size());

    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(nf + nc, nf + nc);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(nf + nc);
    for (int i = 0; i < nf; ++i) {
        for (int j = 0; j < nf; ++j) {
            A(i, j) = K(free_dofs[i], free_dofs[j]);
        }
        b[i] = F[free_dofs[i]];
        for (int j = 0; j < ndof; ++j) {
            if (is_pres[static_cast<size_t>(j)]) {
                b[i] -= K(free_dofs[i], j) * up[j];
            }
        }
    }
    for (int r = 0; r < nc; ++r) {
        // C[r, s] = 1; C[r, m] = -w  (constraint u_s - sum w u_m = 0)
        for (int j = 0; j < nf; ++j) {
            const int d = free_dofs[j];
            double c = 0.0;
            if (d == kept[r]->slave) {
                c = 1.0;
            }
            for (const auto& [m, w] : kept[r]->masters) {
                if (d == m) {
                    c -= w;
                }
            }
            A(nf + r, j) = c;
            A(j, nf + r) = c;
        }
        double rhs = 0.0;
        for (const auto& [m, w] : kept[r]->masters) {
            if (is_pres[static_cast<size_t>(m)]) {
                rhs += w * up[m];
            }
        }
        b[nf + r] = rhs;
    }
    const Eigen::VectorXd sol = A.partialPivLu().solve(b);

    SaddleResult out;
    out.u = up;
    for (int i = 0; i < nf; ++i) {
        out.u[free_dofs[i]] = sol[i];
    }
    out.lambda = Eigen::VectorXd::Zero(rows.size());
    for (int r = 0; r < nc; ++r) {
        out.lambda[kept_idx[r]] = sol[nf + r];
    }
    return out;
}

// ---------------------------------------------------------------------------
// C3D8R two-block patch-test model
// ---------------------------------------------------------------------------

struct PatchModel {
    entt::registry registry;
    std::vector<entt::entity> nodes;
    std::vector<Vec3> pos;
    std::vector<entt::entity> elements;
    std::vector<std::array<int, 8>> conn;

    int dof(int node, int c) const { return 3 * node + c; }
    int ndof() const { return 3 * static_cast<int>(pos.size()); }

    void add_node(const Vec3& p) {
        const entt::entity e = registry.create();
        registry.emplace<Component::Position>(e, p.x(), p.y(), p.z());
        nodes.push_back(e);
        pos.push_back(p);
    }

    void add_hexa(const std::array<int, 8>& c) {
        const entt::entity e = registry.create();
        Component::Connectivity conn_c;
        conn_c.nodes.reserve(8);
        for (int n : c) {
            conn_c.nodes.push_back(nodes[static_cast<size_t>(n)]);
        }
        registry.emplace<Component::Connectivity>(e, std::move(conn_c));
        elements.push_back(e);
        conn.push_back(c);
    }

    Eigen::Matrix<double, 6, 6> D;  // Voigt (11,22,33,12,13,23)
};

Eigen::Matrix<double, 6, 6> isotropic_D(double E, double nu) {
    const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double mu = E / (2.0 * (1.0 + nu));
    Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Zero();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            D(i, j) = (i == j) ? (lambda + 2.0 * mu) : lambda;
        }
        D(3 + i, 3 + i) = mu;
    }
    return D;
}

Eigen::MatrixXd assemble_dense(PatchModel& model) {
    const int ndof = model.ndof();
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(ndof, ndof);
    for (size_t e = 0; e < model.elements.size(); ++e) {
        Eigen::MatrixXd Ke;
        compute_c3d8r_stiffness_matrix(model.registry, model.elements[e], model.D, Ke);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                for (int ci = 0; ci < 3; ++ci) {
                    for (int cj = 0; cj < 3; ++cj) {
                        K(model.dof(model.conn[e][static_cast<size_t>(i)], ci),
                          model.dof(model.conn[e][static_cast<size_t>(j)], cj)) +=
                            Ke(3 * i + ci, 3 * j + cj);
                    }
                }
            }
        }
    }
    return K;
}

// Independent continuum loading for these axis-aligned rectangular meshes:
// sigma = D * sym(grad u), t = sigma*n on x/y exterior faces. Uniform
// traction on a rectangular Q4 face integrates to area*t/4 at each corner.
// Do not derive F from K*u: that would hide stiffness/assembly errors.
Eigen::VectorXd affine_lateral_loads(const PatchModel& model,
                                    const Eigen::Matrix3d& A) {
    Eigen::Vector<double, 6> strain;
    strain << A(0, 0), A(1, 1), A(2, 2), A(0, 1) + A(1, 0),
        A(0, 2) + A(2, 0), A(1, 2) + A(2, 1);
    const Eigen::Vector<double, 6> s = model.D * strain;
    Eigen::Matrix3d stress;
    stress << s[0], s[3], s[4], s[3], s[1], s[5], s[4], s[5], s[2];
    const std::array<std::array<int, 4>, 4> faces = {{
        {0, 3, 7, 4}, {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 2, 6, 7}}};
    Eigen::VectorXd F = Eigen::VectorXd::Zero(model.ndof());
    for (const auto& conn : model.conn) {
        for (int f = 0; f < 4; ++f) {
            const int axis = f / 2;
            const double side = static_cast<double>(f % 2);
            const auto& face = faces[static_cast<size_t>(f)];
            bool exterior = true;
            for (int local : face) {
                exterior = exterior &&
                    std::abs(model.pos[conn[local]][axis] - side) < 1e-12;
            }
            if (!exterior) continue;
            const Vec3& p0 = model.pos[conn[face[0]]];
            const double area =
                (model.pos[conn[face[1]]] - p0)
                    .cross(model.pos[conn[face[3]]] - p0).norm();
            const Vec3 nodal_force =
                (2.0 * side - 1.0) * stress.col(axis) * (area / 4.0);
            for (int local : face) {
                F.segment<3>(model.dof(conn[local], 0)) += nodal_force;
            }
        }
    }
    return F;
}

// Two-block model: lower block [0,1]^2 x [0,1] meshed 1x1x1 (master side,
// interface z=1); upper block [0,1]^2 x [1,2] meshed 2x2x1 (slave side,
// interface z=1). Interface nodes are duplicated between the blocks.
struct TwoBlockModel {
    PatchModel model;
    std::vector<Facet> slave_facets;
    std::vector<std::array<int, 4>> slave_nodes;
    std::vector<Facet> master_facets;
    std::vector<std::array<int, 4>> master_nodes;
    std::vector<int> bottom_nodes;
    std::vector<int> slave_iface_nodes;
    std::vector<int> master_iface_nodes;
};

TwoBlockModel build_two_block() {
    TwoBlockModel tb;
    tb.model.D = isotropic_D(1000.0, 0.25);

    // Lower block (1 hexa), nodes 0..7 (Abaqus ordering).
    tb.model.add_node(Vec3(0, 0, 0));
    tb.model.add_node(Vec3(1, 0, 0));
    tb.model.add_node(Vec3(1, 1, 0));
    tb.model.add_node(Vec3(0, 1, 0));
    tb.model.add_node(Vec3(0, 0, 1));
    tb.model.add_node(Vec3(1, 0, 1));
    tb.model.add_node(Vec3(1, 1, 1));
    tb.model.add_node(Vec3(0, 1, 1));
    tb.model.add_hexa({0, 1, 2, 3, 4, 5, 6, 7});
    tb.bottom_nodes = {0, 1, 2, 3};
    tb.master_iface_nodes = {4, 5, 6, 7};

    // Upper block: 3x3 node layers at z=1 (idx 8..16) and z=2 (idx 17..25).
    auto upper_index = [](int i, int j, int k) {
        return 8 + k * 9 + j * 3 + i;
    };
    for (int k = 0; k < 2; ++k) {
        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 3; ++i) {
                tb.model.add_node(Vec3(0.5 * i, 0.5 * j, 1.0 + k));
            }
        }
    }
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            tb.model.add_hexa({upper_index(i, j, 0), upper_index(i + 1, j, 0),
                               upper_index(i + 1, j + 1, 0), upper_index(i, j + 1, 0),
                               upper_index(i, j, 1), upper_index(i + 1, j, 1),
                               upper_index(i + 1, j + 1, 1), upper_index(i, j + 1, 1)});
        }
    }
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            tb.slave_iface_nodes.push_back(upper_index(i, j, 0));
        }
    }

    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            tb.slave_facets.push_back(rect_facet(0.5 * i, 0.5 * j,
                                                 0.5 * (i + 1), 0.5 * (j + 1), 1.0));
            tb.slave_nodes.push_back({upper_index(i, j, 0), upper_index(i + 1, j, 0),
                                      upper_index(i + 1, j + 1, 0),
                                      upper_index(i, j + 1, 0)});
        }
    }
    tb.master_facets.push_back(rect_facet(0.0, 0.0, 1.0, 1.0, 1.0));
    tb.master_nodes.push_back({4, 5, 6, 7});
    return tb;
}

std::vector<TieRow> rows_from_weights(const TwoBlockModel& tb,
                                      const TieWeights& w) {
    std::vector<TieRow> rows;
    for (const auto& row : w.rows) {
        for (int c = 0; c < 3; ++c) {
            TieRow r;
            r.slave = tb.model.dof(row.slave, c);
            for (size_t i = 0; i < row.masters.size(); ++i) {
                r.masters.emplace_back(tb.model.dof(row.masters[i], c),
                                       row.weights[i]);
            }
            rows.push_back(std::move(r));
        }
    }
    return rows;
}

Eigen::SparseMatrix<double, Eigen::RowMajor> to_sparse(const Eigen::MatrixXd& Kd) {
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(static_cast<size_t>(Kd.rows() * Kd.cols()));
    for (int i = 0; i < Kd.rows(); ++i) {
        for (int j = 0; j < Kd.cols(); ++j) {
            if (Kd(i, j) != 0.0) {
                trips.emplace_back(i, j, Kd(i, j));
            }
        }
    }
    Eigen::SparseMatrix<double, Eigen::RowMajor> K(Kd.rows(), Kd.cols());
    K.setFromTriplets(trips.begin(), trips.end());
    return K;
}

// Prescribes u = A p on the bottom (z=0) and top (z=2), and applies the
// matching continuum tractions on the lateral boundary. Both tension and
// shear must reproduce the affine field with strict component tolerances.
void run_patch_test(const Eigen::Matrix3d& A, const Vec3& tol) {
    TwoBlockModel tb = build_two_block();
    const Eigen::MatrixXd Kd = assemble_dense(tb.model);
    const Eigen::SparseMatrix<double, Eigen::RowMajor> K = to_sparse(Kd);
    const Eigen::VectorXd F = affine_lateral_loads(tb.model, A);

    const TieWeights w = tiemortar::assemble_tie_weights(
        tb.slave_facets, tb.slave_nodes, tb.master_facets, tb.master_nodes, 7);
    ASSERT_EQ(w.rows.size(), 9u);
    ASSERT_EQ(w.untied.size(), 0u);
    for (const auto& row : w.rows) {
        EXPECT_NEAR(row.offdiag_mass, 0.0, 1e-10);
    }

    const std::vector<TieRow> rows = rows_from_weights(tb, w);
    ASSERT_EQ(rows.size(), 27u);

    std::vector<int> prescribed;
    Eigen::VectorXd pres_val;
    auto prescribe_node = [&](int n) {
        const Vec3& p = tb.model.pos[static_cast<size_t>(n)];
        const Vec3 ue = A * p;
        for (int c = 0; c < 3; ++c) {
            prescribed.push_back(tb.model.dof(n, c));
            pres_val.conservativeResize(pres_val.size() + 1);
            pres_val[pres_val.size() - 1] = ue[c];
        }
    };
    for (int n : tb.bottom_nodes) {
        prescribe_node(n);
    }
    for (int n = 17; n <= 25; ++n) {  // top layer (z=2)
        prescribe_node(n);
    }

    Eigen::VectorXd u;
    ASSERT_TRUE(tiemortar::solve_with_tie_elimination(
        K, F, rows, prescribed, pres_val, u));

    // Exact linear field u = A p at every node (patch test, per component).
    for (size_t n = 0; n < tb.model.pos.size(); ++n) {
        const Vec3 p = tb.model.pos[n];
        const Vec3 ue = A * p;
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(u[tb.model.dof(static_cast<int>(n), c)], ue[c], tol[c])
                << "node " << n << " comp " << c;
        }
    }

    // Tie constraints are satisfied exactly by the recovered solution.
    for (const auto& row : w.rows) {
        for (int c = 0; c < 3; ++c) {
            double us = u[tb.model.dof(row.slave, c)];
            double interp = 0.0;
            for (size_t i = 0; i < row.masters.size(); ++i) {
                interp += row.weights[i] * u[tb.model.dof(row.masters[i], c)];
            }
            EXPECT_NEAR(us, interp, 1e-12)
                << "slave " << row.slave << " comp " << c;
        }
    }

    // Independent saddle-point cross-check on the assembled system.
    const SaddleResult sad = solve_saddle(Kd, F, rows, prescribed, pres_val);
    for (int i = 0; i < tb.model.ndof(); ++i) {
        EXPECT_NEAR(u[i], sad.u[i], 1e-9);
    }

    // Upper-block equilibrium: the tie reactions on the slave side balance
    // the prescribed reactions on the top face (per component). The lateral
    // loads have zero resultant on this block for a constant stress field.
    const Eigen::VectorXd r = Kd * u - F;
    Vec3 rsum = Vec3::Zero();
    for (int n : tb.slave_iface_nodes) {
        for (int c = 0; c < 3; ++c) {
            rsum[c] += r[tb.model.dof(n, c)];
        }
    }
    Vec3 rtop = Vec3::Zero();
    for (int n = 17; n <= 25; ++n) {
        for (int c = 0; c < 3; ++c) {
            rtop[c] += r[tb.model.dof(n, c)];
        }
    }
    EXPECT_NEAR(rsum.x() + rtop.x(), 0.0, 1e-7);
    EXPECT_NEAR(rsum.y() + rtop.y(), 0.0, 1e-7);
    EXPECT_NEAR(rsum.z() + rtop.z(), 0.0, 1e-7);
}

}  // namespace

// ===========================================================================
// 1. Dual basis (Eqs. 17-20)
// ===========================================================================

TEST(TieDualBasis, QuadBiorthogonalityAndPartitionOfUnity) {
    const Facet f = rect_facet(0.0, 0.0, 1.0, 1.0, 0.0);
    Eigen::Matrix4d a;
    ASSERT_TRUE(tiemortar::build_dual_basis(f, a));

    for (int A = 0; A < 4; ++A) {
        for (int B = 0; B < 4; ++B) {
            double nab = gauss_facet(f, 4, [&](const Vec2& xi, double N[4]) {
                double Nhat = 0.0;
                for (int C = 0; C < 4; ++C) {
                    Nhat += a(A, C) * N[C];
                }
                (void)xi;
                return Nhat * N[B];
            });
            const double expect = (A == B)
                ? gauss_facet(f, 4, [&](const Vec2&, double N[4]) { return N[A]; })
                : 0.0;
            EXPECT_NEAR(nab, expect, 1e-12) << "A=" << A << " B=" << B;
        }
    }
    // Consistency: sum_A N_hat_A = 1 at arbitrary points.
    for (const Vec2& xi : {Vec2(-0.3, 0.2), Vec2(0.6, -0.7), Vec2(0.1, 0.9)}) {
        double N[4];
        mortar::facet_shape(f, xi, N);
        double sum = 0.0;
        for (int A = 0; A < 4; ++A) {
            for (int C = 0; C < 4; ++C) {
                sum += a(A, C) * N[C];
            }
        }
        EXPECT_NEAR(sum, 1.0, 1e-14);
    }
}

TEST(TieDualBasis, ScaledRectangle) {
    const Facet f = rect_facet(1.0, -2.0, 5.0, 0.0, 3.0);  // 4 x 2, off-plane
    Eigen::Matrix4d a;
    ASSERT_TRUE(tiemortar::build_dual_basis(f, a));
    for (int A = 0; A < 4; ++A) {
        for (int B = 0; B < 4; ++B) {
            double nab = gauss_facet(f, 4, [&](const Vec2& xi, double N[4]) {
                double Nhat = 0.0;
                for (int C = 0; C < 4; ++C) {
                    Nhat += a(A, C) * N[C];
                }
                (void)xi;
                return Nhat * N[B];
            });
            const double expect = (A == B)
                ? gauss_facet(f, 4, [&](const Vec2&, double N[4]) { return N[A]; })
                : 0.0;
            EXPECT_NEAR(nab, expect, 1e-11) << "A=" << A << " B=" << B;
        }
    }
}

TEST(TieDualBasis, UnitChangesPreserveCoefficientsAndRejectCollapsedFacets) {
    Eigen::Matrix4d reference;
    ASSERT_TRUE(tiemortar::build_dual_basis(rect_facet(0, 0, 1, 1, 0), reference));
    for (double h : {1e-9, 1e-3, .1, 1., 1e3, 1e9}) {
        Eigen::Matrix4d a;
        ASSERT_TRUE(tiemortar::build_dual_basis(rect_facet(0, 0, h, h, 0), a)) << h;
        EXPECT_LT((a-reference).norm(), 1e-11) << h;
    }
    Eigen::Matrix4d a;
    EXPECT_FALSE(tiemortar::build_dual_basis(rect_facet(0, 0, 1, 0, 0), a));
    EXPECT_FALSE(tiemortar::build_dual_basis(rect_facet(0, 0, 0, 0, 0), a));
}

TEST(TieDualBasis, TriangleUsesOnlyActiveMassBlock) {
    for (double h : {1e-9, .1, 1., 1e9}) {
        Facet f;
        f.nnodes = 3;
        f.x[0] = Vec3(0, 0, 0);
        f.x[1] = Vec3(h, 0, 0);
        f.x[2] = Vec3(0, h, 0);
        Eigen::Matrix4d a;
        ASSERT_TRUE(tiemortar::build_dual_basis(f, a));
        // Exact linear triangle dual: Nhat_A = 4 N_A - 1.
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                EXPECT_NEAR(a(i,j), i == j ? 3. : -1., 1e-12);
        EXPECT_DOUBLE_EQ(a.row(3).norm(), 0.);
        EXPECT_DOUBLE_EQ(a.col(3).norm(), 0.);
    }
}

TEST(TieWeights, SmallMatchedInterfaceRemainsTied) {
    for (double h : {.001, .01, .1, 1.}) {
        const auto f = rect_facet(0, 0, h, h, 0);
        const auto w = tiemortar::assemble_tie_weights(
            {f}, {{0,1,2,3}}, {f}, {{4,5,6,7}});
        ASSERT_EQ(w.rows.size(), 4) << h;
        EXPECT_TRUE(w.degenerate_facets.empty());
        EXPECT_TRUE(w.untied.empty());
        for (const auto& row : w.rows) {
            ASSERT_EQ(row.masters.size(), 1);
            EXPECT_EQ(row.masters[0], row.slave + 4);
            EXPECT_NEAR(row.weights[0], 1., 1e-11);
        }
    }
}

TEST(TieWeights, Triangle28MatchesIndependentlyMeasuredS49) {
    const auto nodes = s49fixture::nodes();
    const auto sf = s49fixture::slave_faces();
    const auto mf = s49fixture::master_faces();
    auto facets = [&](const auto& faces) {
        std::vector<Facet> result;
        for (const auto& conn : faces) {
            Facet f;
            f.nnodes = 3;
            for (int i = 0; i < 3; ++i) f.x[i] = nodes.at(conn[i]);
            result.push_back(f);
        }
        return result;
    };
    const auto w = tiemortar::assemble_tie_weights(facets(sf), sf, facets(mf), mf,
                                                   7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), s49fixture::slave_ids.size());
    for (const auto& row : w.rows) {
        const auto si = std::find(s49fixture::slave_ids.begin(), s49fixture::slave_ids.end(), row.slave);
        ASSERT_NE(si, s49fixture::slave_ids.end());
        const auto index = static_cast<size_t>(si - s49fixture::slave_ids.begin());
        std::map<int, double> actual;
        for (size_t j = 0; j < row.masters.size(); ++j) actual[row.masters[j]] = row.weights[j];
        for (size_t j = 0; j < s49fixture::master_ids.size(); ++j)
            EXPECT_NEAR(actual[s49fixture::master_ids[j]], s49fixture::weights[index][j], 1e-12)
                << "slave=" << row.slave << " master=" << s49fixture::master_ids[j];
    }
    // A traversal change cannot count shared-edge samples twice.
    auto reversed = mf;
    std::reverse(reversed.begin(), reversed.end());
    const auto reordered = tiemortar::assemble_tie_weights(facets(sf), sf, facets(reversed),
                                                           reversed, 7, 0.0, true);
    ASSERT_TRUE(reordered.error.empty()) << reordered.error;
    ASSERT_EQ(reordered.rows.size(), w.rows.size());
    for (size_t i = 0; i < w.rows.size(); ++i) {
        EXPECT_EQ(reordered.rows[i].slave, w.rows[i].slave);
        EXPECT_EQ(reordered.rows[i].masters, w.rows[i].masters);
        ASSERT_EQ(reordered.rows[i].weights.size(), w.rows[i].weights.size());
        for (size_t j = 0; j < w.rows[i].weights.size(); ++j)
            EXPECT_NEAR(reordered.rows[i].weights[j], w.rows[i].weights[j], 1e-12);
    }
}

TEST(TieWeights, Triangle28SupportsPartialCoverage) {
    // s64_1 scope: a slave facet covered only in part samples the covered
    // part only. The local dual is built from the hitting samples, so the rows
    // still reproduce a linear field (here: the node coordinates).
    Facet s;
    s.nnodes = 3;
    s.x[0] = Vec3(0,0,0); s.x[1] = Vec3(1,0,0); s.x[2] = Vec3(0,1,0);
    Facet m = s;
    m.x[1] *= 0.8;
    const auto w = tiemortar::assemble_tie_weights({s}, {{0,1,2,-1}},
                                                   {m}, {{3,4,5,-1}}, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), 3u);
    std::map<int, Vec3> master_xyz = {{3, m.x[0]}, {4, m.x[1]}, {5, m.x[2]}};
    for (const auto& row : w.rows) {
        double sum = 0.0;
        Vec3 x = Vec3::Zero();
        for (size_t j = 0; j < row.masters.size(); ++j) {
            sum += row.weights[j];
            x += row.weights[j] * master_xyz.at(row.masters[j]);
        }
        EXPECT_NEAR(sum, 1.0, 1e-12);
        EXPECT_NEAR(x.x(), s.x[static_cast<size_t>(row.slave)].x(), 1e-12);
        EXPECT_NEAR(x.y(), s.x[static_cast<size_t>(row.slave)].y(), 1e-12);
    }
}

TEST(TieWeights, Quad49MatchesIndependentlyMeasuredS06) {
    const auto nodes = s06fixture::nodes();
    const auto sf = s06fixture::slave_faces();
    const auto mf = s06fixture::master_faces();
    auto facets = [&](const auto& faces) {
        std::vector<Facet> result;
        for (const auto& conn : faces) {
            Facet f;
            f.nnodes = kQuad;
            for (int i = 0; i < 4; ++i) f.x[static_cast<size_t>(i)] = nodes.at(conn[static_cast<size_t>(i)]);
            result.push_back(f);
        }
        return result;
    };
    const auto w = tiemortar::assemble_tie_weights(facets(sf), sf, facets(mf), mf,
                                                  7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), s06fixture::slave_ids.size());
    for (const auto& row : w.rows) {
        const auto si = std::find(s06fixture::slave_ids.begin(), s06fixture::slave_ids.end(), row.slave);
        ASSERT_NE(si, s06fixture::slave_ids.end());
        const auto index = static_cast<size_t>(si - s06fixture::slave_ids.begin());
        std::map<int, double> actual;
        for (size_t j = 0; j < row.masters.size(); ++j) actual[row.masters[j]] = row.weights[j];
        for (size_t j = 0; j < s06fixture::master_ids.size(); ++j)
            EXPECT_NEAR(actual[s06fixture::master_ids[j]], s06fixture::weights[index][j], 1e-12)
                << "slave=" << row.slave << " master=" << s06fixture::master_ids[j];
    }
    // A traversal change cannot count shared-edge samples twice.
    auto reversed = mf;
    std::reverse(reversed.begin(), reversed.end());
    const auto reordered = tiemortar::assemble_tie_weights(facets(sf), sf, facets(reversed),
                                                          reversed, 7, 0.0, true);
    ASSERT_TRUE(reordered.error.empty()) << reordered.error;
    ASSERT_EQ(reordered.rows.size(), w.rows.size());
    for (size_t i = 0; i < w.rows.size(); ++i) {
        EXPECT_EQ(reordered.rows[i].slave, w.rows[i].slave);
        EXPECT_EQ(reordered.rows[i].masters, w.rows[i].masters);
        ASSERT_EQ(reordered.rows[i].weights.size(), w.rows[i].weights.size());
        for (size_t j = 0; j < w.rows[i].weights.size(); ++j)
            EXPECT_NEAR(reordered.rows[i].weights[j], w.rows[i].weights[j], 1e-12);
    }
}

// s64_1: two adjacent Q4 slave faces tied to 28 T3 master faces, the second
// face only ~38% covered. Each facet's local dual uses its hitting samples
// only, so the shared nodes accumulate both faces and the nodes outside the
// coverage extrapolate with signed weights. Compares the full 6x24 mapping
// with the measured Abaqus basis-displacement matrix
// (abaqus-research/evidence/2026-12-02-s64-1-partial-tie).
TEST(TieWeights, Quad49PartialCoverageMatchesIndependentlyMeasuredS64) {
    const auto nodes = s64fixture::nodes();
    std::vector<Facet> sf;
    for (const auto& conn : s64fixture::slave_faces) {
        Facet f;
        f.nnodes = kQuad;
        for (int i = 0; i < 4; ++i) {
            f.x[static_cast<size_t>(i)] = nodes.at(conn[static_cast<size_t>(i)]);
        }
        sf.push_back(f);
    }
    std::vector<Facet> mf;
    std::vector<std::array<int, 4>> mconn;
    for (const auto& conn : s64fixture::master_faces()) {
        Facet f;
        f.nnodes = 3;
        for (int i = 0; i < 3; ++i) {
            f.x[static_cast<size_t>(i)] = nodes.at(conn[static_cast<size_t>(i)]);
        }
        mf.push_back(f);
        mconn.push_back({conn[0], conn[1], conn[2], -1});
    }
    const std::vector<std::array<int, 4>> sconn(
        s64fixture::slave_faces.begin(), s64fixture::slave_faces.end());
    const auto w = tiemortar::assemble_tie_weights(sf, sconn, mf, mconn, 7, 0.0,
                                                   true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), s64fixture::slave_ids.size());
    for (const auto& row : w.rows) {
        const auto it = std::find(s64fixture::slave_ids.begin(),
                                  s64fixture::slave_ids.end(), row.slave);
        ASSERT_NE(it, s64fixture::slave_ids.end());
        const auto index =
            static_cast<size_t>(it - s64fixture::slave_ids.begin());
        EXPECT_NEAR(row.diag_mass, s64fixture::denominator[index], 1e-12)
            << "slave=" << row.slave;
        std::map<int, double> actual;
        for (size_t j = 0; j < row.masters.size(); ++j) {
            actual[row.masters[j]] += row.weights[j];
        }
        for (size_t j = 0; j < s64fixture::master_ids.size(); ++j) {
            EXPECT_NEAR(actual[s64fixture::master_ids[j]],
                        s64fixture::weights[index][j], 1e-12)
                << "slave=" << row.slave
                << " master=" << s64fixture::master_ids[j];
        }
    }
    // The nodes outside the covered part stay constrained only through the
    // signed extrapolation of the partial local transform.
    for (const auto& row : w.rows) {
        if (row.slave != 13 && row.slave != 16) continue;
        double min_w = 0.0;
        for (double v : row.weights) min_w = std::min(min_w, v);
        EXPECT_LT(min_w, -1e-3) << "slave=" << row.slave;
    }
    // The pair-screen padding of the real run must not change the hit set.
    const auto padded = tiemortar::assemble_tie_weights(sf, sconn, mf, mconn, 7,
                                                        0.2, true);
    ASSERT_TRUE(padded.error.empty()) << padded.error;
    ASSERT_EQ(padded.rows.size(), w.rows.size());
    for (size_t i = 0; i < w.rows.size(); ++i) {
        ASSERT_EQ(padded.rows[i].masters, w.rows[i].masters);
        ASSERT_EQ(padded.rows[i].weights.size(), w.rows[i].weights.size());
        for (size_t j = 0; j < w.rows[i].weights.size(); ++j) {
            EXPECT_NEAR(padded.rows[i].weights[j], w.rows[i].weights[j], 1e-14);
        }
    }
}

TEST(TieWeights, Quad49PartialCoverageActivatesOnlySampleMaxima) {
    // S66 model2, element 8: 18/49 samples hit the finite master face.
    // They only maximize at local nodes 0 and 3 (input nodes 10 and 14).
    // The sampled mass still has rank four, but nodes 11 and 15 must not
    // receive extrapolated rows (abaqus-research 8728cdfc, S66 node selection).
    const Vec3 origin(1.884295, 9.836329, 2.0);
    Facet slave = rect_facet(-0.75, 0.75, 0.75, 2.25, 2.0);
    for (size_t i = 0; i < 4; ++i) slave.x[i] -= origin;
    Facet master = rect_facet(0, 0, 1, 1, 0.0);
    master.x[1] = Vec3(-7.818662, 12.255548, 2.0) - origin;
    master.x[2] = Vec3(-12.657100, -7.150367, 2.0) - origin;
    master.x[3] = Vec3(-2.954143, -9.569586, 2.0) - origin;
    const auto w = tiemortar::assemble_tie_weights(
        {slave}, {{10, 11, 15, 14}}, {master}, {{101, 102, 103, 104}},
        7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), 2u);
    EXPECT_EQ(w.rows[0].slave, 10);
    EXPECT_EQ(w.rows[1].slave, 14);
    std::vector<int> untied = w.untied;
    std::sort(untied.begin(), untied.end());
    EXPECT_EQ(untied, (std::vector<int>{11, 15}));
    for (const auto& row : w.rows) {
        double sum = 0.0;
        for (double weight : row.weights) sum += weight;
        EXPECT_NEAR(sum, 1.0, 1e-12) << "slave=" << row.slave;
    }
}

// An explicit tie position tolerance must activate slave nodes that are
// within the requested distance of the finite master face, even when no
// hitting sample maximizes the slave shape function there. Unit-square slave
// over a coplanar master covering x = [0, 0.4]: 21 of 49 samples hit, the
// sampled mass is full rank, and the sample-maxima rule alone activates only
// the two left nodes. The right nodes sit 0.6 from the master, so a tolerance
// of 1 must keep their valid extrapolation rows instead of silently dropping
// the requested constraints.
TEST(TieWeights, ExplicitToleranceActivatesNodesWithinMasterDistance) {
    const Facet slave = rect_facet(0.0, 0.0, 1.0, 1.0, 0.0);
    const Facet master = rect_facet(0.0, 0.0, 0.4, 1.0, 0.0);
    const std::vector<std::array<int, 4>> slave_ids{{0, 1, 2, 3}};
    const std::vector<std::array<int, 4>> master_ids{{10, 11, 12, 13}};

    // Default (no explicit tolerance): sample-maxima selection only.
    const auto strict = tiemortar::assemble_tie_weights(
        {slave}, slave_ids, {master}, master_ids, 7, 0.0, true);
    ASSERT_TRUE(strict.error.empty()) << strict.error;
    ASSERT_EQ(strict.rows.size(), 2u);
    EXPECT_EQ(strict.rows[0].slave, 0);
    EXPECT_EQ(strict.rows[1].slave, 3);

    // Explicit tolerance 1 >= 0.6 activates the two right nodes as well.
    const auto tolerant = tiemortar::assemble_tie_weights(
        {slave}, slave_ids, {master}, master_ids, 7, 0.0, true, 1.0);
    ASSERT_TRUE(tolerant.error.empty()) << tolerant.error;
    EXPECT_TRUE(tolerant.untied.empty());
    ASSERT_EQ(tolerant.rows.size(), 4u);
    std::vector<int> slaves;
    for (const auto& row : tolerant.rows) slaves.push_back(row.slave);
    std::sort(slaves.begin(), slaves.end());
    EXPECT_EQ(slaves, (std::vector<int>{0, 1, 2, 3}));
    for (const auto& row : tolerant.rows) {
        EXPECT_FALSE(row.masters.empty()) << "slave=" << row.slave;
        double sum = 0.0;
        for (double weight : row.weights) sum += weight;
        EXPECT_NEAR(sum, 1.0, 1e-12) << "slave=" << row.slave;
    }

    // A tolerance below the 0.6 distance must not activate them.
    const auto narrow = tiemortar::assemble_tie_weights(
        {slave}, slave_ids, {master}, master_ids, 7, 0.0, true, 0.5);
    ASSERT_TRUE(narrow.error.empty()) << narrow.error;
    EXPECT_EQ(narrow.rows.size(), 2u);
}

// General planar Q4 interface (s42): 7x7 sampling with bilinear-Jacobian
// point weights and Newton inversion of the master's own bilinear map must
// reproduce the natively measured 25x49 mapping (geometric reconstruction
// error 5.55e-15, abaqus-research/evidence/2026-11-02-s42-native).
TEST(TieWeights, Quad49GeneralQuadMatchesIndependentlyMeasuredS42) {
    const auto nodes = s42fixture::nodes();
    const auto sf = s42fixture::slave_faces();
    const auto mf = s42fixture::master_faces();
    auto facets = [&](const auto& faces) {
        std::vector<Facet> result;
        for (const auto& conn : faces) {
            Facet f;
            f.nnodes = kQuad;
            for (int i = 0; i < 4; ++i) f.x[static_cast<size_t>(i)] = nodes.at(conn[static_cast<size_t>(i)]);
            result.push_back(f);
        }
        return result;
    };
    const auto w = tiemortar::assemble_tie_weights(facets(sf), sf, facets(mf), mf,
                                                  7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), s42fixture::slave_ids.size());
    for (const auto& row : w.rows) {
        const auto si = std::find(s42fixture::slave_ids.begin(), s42fixture::slave_ids.end(), row.slave);
        ASSERT_NE(si, s42fixture::slave_ids.end());
        const auto index = static_cast<size_t>(si - s42fixture::slave_ids.begin());
        std::map<int, double> actual;
        for (size_t j = 0; j < row.masters.size(); ++j) actual[row.masters[j]] = row.weights[j];
        for (size_t j = 0; j < s42fixture::master_ids.size(); ++j)
            EXPECT_NEAR(actual[s42fixture::master_ids[j]], s42fixture::weights[index][j], 1e-12)
                << "slave=" << row.slave << " master=" << s42fixture::master_ids[j];
    }
    // A traversal change cannot count shared-edge samples twice.
    auto reversed = mf;
    std::reverse(reversed.begin(), reversed.end());
    const auto reordered = tiemortar::assemble_tie_weights(facets(sf), sf, facets(reversed),
                                                          reversed, 7, 0.0, true);
    ASSERT_TRUE(reordered.error.empty()) << reordered.error;
    ASSERT_EQ(reordered.rows.size(), w.rows.size());
    for (size_t i = 0; i < w.rows.size(); ++i) {
        EXPECT_EQ(reordered.rows[i].slave, w.rows[i].slave);
        EXPECT_EQ(reordered.rows[i].masters, w.rows[i].masters);
        ASSERT_EQ(reordered.rows[i].weights.size(), w.rows[i].weights.size());
        for (size_t j = 0; j < w.rows[i].weights.size(); ++j)
            EXPECT_NEAR(reordered.rows[i].weights[j], w.rows[i].weights[j], 1e-12);
    }
}

TEST(TieWeights, EqualWeightMixedMatchesIndependentlyMeasuredS51) {
    const auto nodes = s51fixture::nodes();
    const auto sf = s51fixture::slave_faces();
    const auto mf = s51fixture::master_faces();
    auto facets = [&](const auto& faces) {
        std::vector<Facet> result;
        for (const auto& conn : faces) {
            Facet f;
            f.nnodes = conn[3] == -1 ? 3 : 4;
            for (int i = 0; i < f.nnodes; ++i) f.x[static_cast<size_t>(i)] = nodes.at(conn[static_cast<size_t>(i)]);
            result.push_back(f);
        }
        return result;
    };
    const auto w = tiemortar::assemble_tie_weights(facets(sf), sf, facets(mf), mf,
                                                  7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), s51fixture::slave_ids.size());
    for (const auto& row : w.rows) {
        const auto si = std::find(s51fixture::slave_ids.begin(), s51fixture::slave_ids.end(), row.slave);
        ASSERT_NE(si, s51fixture::slave_ids.end());
        const auto index = static_cast<size_t>(si - s51fixture::slave_ids.begin());
        std::map<int, double> actual;
        for (size_t j = 0; j < row.masters.size(); ++j) actual[row.masters[j]] = row.weights[j];
        for (size_t j = 0; j < s51fixture::master_ids.size(); ++j)
            EXPECT_NEAR(actual[s51fixture::master_ids[j]], s51fixture::weights[index][j], 1e-12)
                << "slave=" << row.slave << " master=" << s51fixture::master_ids[j];
    }
    // A traversal change cannot count shared-edge samples twice.
    auto reversed = mf;
    std::reverse(reversed.begin(), reversed.end());
    const auto reordered = tiemortar::assemble_tie_weights(facets(sf), sf, facets(reversed),
                                                          reversed, 7, 0.0, true);
    ASSERT_TRUE(reordered.error.empty()) << reordered.error;
    ASSERT_EQ(reordered.rows.size(), w.rows.size());
    for (size_t i = 0; i < w.rows.size(); ++i) {
        EXPECT_EQ(reordered.rows[i].slave, w.rows[i].slave);
        EXPECT_EQ(reordered.rows[i].masters, w.rows[i].masters);
        ASSERT_EQ(reordered.rows[i].weights.size(), w.rows[i].weights.size());
        for (size_t j = 0; j < w.rows[i].weights.size(); ++j)
            EXPECT_NEAR(reordered.rows[i].weights[j], w.rows[i].weights[j], 1e-12);
    }
}

TEST(TieWeights, Quad49GapCouplingMatchesIndependentlyMeasuredS41) {
    const auto nodes = s41fixture::nodes();
    const auto sf = s41fixture::slave_faces();
    const auto mf = s41fixture::master_faces();
    auto facets = [&](const auto& faces) {
        std::vector<Facet> result;
        for (const auto& conn : faces) {
            Facet f;
            f.nnodes = kQuad;
            for (int i = 0; i < 4; ++i) f.x[static_cast<size_t>(i)] = nodes.at(conn[static_cast<size_t>(i)]);
            result.push_back(f);
        }
        return result;
    };
    // Screen tolerance >= the retained gap, as the preprocessor passes the
    // tie position tolerance.
    const auto w = tiemortar::assemble_tie_weights(facets(sf), sf, facets(mf), mf,
                                                  7, 0.5, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), s41fixture::slave_ids.size());
    for (const auto& row : w.rows) {
        const auto si = std::find(s41fixture::slave_ids.begin(), s41fixture::slave_ids.end(), row.slave);
        ASSERT_NE(si, s41fixture::slave_ids.end());
        const auto a = static_cast<size_t>(si - s41fixture::slave_ids.begin());
        auto master_index = [&](int node) {
            const auto bi = std::find(s41fixture::master_ids.begin(), s41fixture::master_ids.end(), node);
            EXPECT_NE(bi, s41fixture::master_ids.end());
            return static_cast<size_t>(bi - s41fixture::master_ids.begin());
        };
        // Combined coefficient of u_{B,d} in the constraint for u_{A,c}:
        // same-component W plus the retained-gap coupling matrix.
        double coef[3][9][3] = {};
        for (size_t j = 0; j < row.masters.size(); ++j) {
            const size_t b = master_index(row.masters[j]);
            for (int c = 0; c < 3; ++c) coef[c][b][c] += row.weights[j];
        }
        for (size_t j = 0; j < row.offset_masters.size(); ++j) {
            const size_t b = master_index(row.offset_masters[j]);
            for (int c = 0; c < 3; ++c)
                for (int d = 0; d < 3; ++d)
                    coef[c][b][d] += row.offset_weights[j](c, d);
        }
        for (int c = 0; c < 3; ++c)
            for (size_t b = 0; b < s41fixture::master_ids.size(); ++b)
                for (int d = 0; d < 3; ++d)
                    EXPECT_NEAR(coef[c][b][d], s41fixture::coeffs[a][c][b][d], 1e-12)
                        << "slave=" << row.slave << " c=" << c
                        << " master=" << s41fixture::master_ids[b] << " d=" << d;
    }
}

TEST(TieWeights, RetainedGapFollowsMasterNormalRotation) {
    // A master surface tilted by u3 = s*x drags the retained gap vector with
    // the surface normal: the slave gains the tangential displacement
    // u1 = -s*g while u3 = s*x interpolates as usual.
    const double g = 0.05;
    const double s = 1e-3;
    const Facet sl = rect_facet(0, 0, 1, 1, g);
    const Facet m = rect_facet(0, 0, 1, 1, 0);
    const auto w = tiemortar::assemble_tie_weights({sl}, {{0,1,2,3}},
                                                   {m}, {{4,5,6,7}}, 7, 1.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), 4);
    const std::vector<Vec3> slave_xyz = {sl.x[0], sl.x[1], sl.x[2], sl.x[3]};
    const std::vector<Vec3> master_xyz = {m.x[0], m.x[1], m.x[2], m.x[3]};
    for (const auto& row : w.rows) {
        Vec3 u = Vec3::Zero();
        for (size_t j = 0; j < row.masters.size(); ++j) {
            const Vec3& xm = master_xyz[static_cast<size_t>(row.masters[j] - 4)];
            u += row.weights[j] * Vec3(0.0, 0.0, s * xm.x());
        }
        for (size_t j = 0; j < row.offset_masters.size(); ++j) {
            const Vec3& xm = master_xyz[static_cast<size_t>(row.offset_masters[j] - 4)];
            u += row.offset_weights[j] * Vec3(0.0, 0.0, s * xm.x());
        }
        const Vec3& xs = slave_xyz[static_cast<size_t>(row.slave)];
        EXPECT_NEAR(u.x(), -s * g, 1e-12) << "slave=" << row.slave;
        EXPECT_NEAR(u.y(), 0.0, 1e-12) << "slave=" << row.slave;
        EXPECT_NEAR(u.z(), s * xs.x(), 1e-12) << "slave=" << row.slave;
    }
}

TEST(TieWeights, ZeroGapInterfaceHasNoNormalRotationCoupling) {
    const Facet s = rect_facet(0, 0, 1, 1, 0);
    const Facet m = rect_facet(0, 0, 1, 1, 0);
    const auto w = tiemortar::assemble_tie_weights({s}, {{0,1,2,3}},
                                                   {m}, {{4,5,6,7}}, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    for (const auto& row : w.rows) {
        EXPECT_TRUE(row.offset_masters.empty());
        EXPECT_TRUE(row.offset_weights.empty());
    }
}

TEST(TieWeights, QuadraticMasterGapUsesCornerGradient) {
    // Conforming Q8 interface with a retained normal gap. S55: the scalar
    // interpolation stays Q8, but the master-normal -> slave-tangential
    // coupling follows the Q4 bilinear map of the four master corners.
    const double g = 0.05;
    const double alpha = 1e-3;
    auto q8_rect = [](double z) {
        TieFacet f;
        f.nnodes = 8;
        f.x[0] = Vec3(-0.5, -0.5, z);
        f.x[1] = Vec3( 0.5, -0.5, z);
        f.x[2] = Vec3( 0.5,  0.5, z);
        f.x[3] = Vec3(-0.5,  0.5, z);
        f.x[4] = Vec3( 0.0, -0.5, z);
        f.x[5] = Vec3( 0.5,  0.0, z);
        f.x[6] = Vec3( 0.0,  0.5, z);
        f.x[7] = Vec3(-0.5,  0.0, z);
        return f;
    };
    const TieFacet sl = q8_rect(g);
    const TieFacet ma = q8_rect(0.0);
    const std::array<int, 8> sids = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::array<int, 8> mids = {8, 9, 10, 11, 12, 13, 14, 15};
    const auto w = tiemortar::assemble_tie_weights({sl}, {sids}, {ma}, {mids},
                                                   7, 0.1, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), 8u);
    std::vector<Vec3> xyz(16);
    for (int i = 0; i < 8; ++i) {
        xyz[static_cast<size_t>(i)] = sl.x[static_cast<size_t>(i)];
        xyz[static_cast<size_t>(8 + i)] = ma.x[static_cast<size_t>(i)];
    }
    auto offset = [](const tiemortar::TieWeightRow& r,
                     int id) -> const Eigen::Matrix3d* {
        for (size_t i = 0; i < r.offset_masters.size(); ++i) {
            if (r.offset_masters[i] == id) return &r.offset_weights[i];
        }
        return nullptr;
    };
    for (const auto& row : w.rows) {
        // Linear normal field: -g * grad(u3) reproduces -g * alpha for both
        // the Q8 and the corner-Q4 gradient (the original S55 probe).
        Vec3 u_lin = Vec3::Zero();
        for (size_t j = 0; j < row.masters.size(); ++j) {
            const Vec3& xm = xyz[static_cast<size_t>(row.masters[j])];
            u_lin += row.weights[j] * Vec3(0.0, 0.0, alpha * xm.x());
        }
        for (size_t j = 0; j < row.offset_masters.size(); ++j) {
            const Vec3& xm = xyz[static_cast<size_t>(row.offset_masters[j])];
            u_lin += row.offset_weights[j] *
                     Vec3(0.0, 0.0, alpha * xm.x());
        }
        EXPECT_NEAR(u_lin.x(), -g * alpha, 1e-12)
            << "slave=" << row.slave;
        EXPECT_NEAR(u_lin.z(), alpha * xyz[static_cast<size_t>(row.slave)].x(),
                    1e-12)
            << "slave=" << row.slave;
    }
    const tiemortar::TieWeightRow* corner_row = nullptr;
    for (const auto& row : w.rows) {
        if (row.slave == 0) corner_row = &row;
    }
    ASSERT_NE(corner_row, nullptr);
    // Quadratic normal field: the corner-Q4 map is constant x^2 = 0.25 on
    // this symmetric facet, so the corner's u1 is zero. The Q8 gradient of
    // the same field would produce +g * alpha instead.
    Vec3 u_quad = Vec3::Zero();
    for (size_t j = 0; j < corner_row->masters.size(); ++j) {
        const Vec3& xm = xyz[static_cast<size_t>(corner_row->masters[j])];
        u_quad += corner_row->weights[j] *
                  Vec3(0.0, 0.0, alpha * xm.x() * xm.x());
    }
    for (size_t j = 0; j < corner_row->offset_masters.size(); ++j) {
        const Vec3& xm =
            xyz[static_cast<size_t>(corner_row->offset_masters[j])];
        u_quad += corner_row->offset_weights[j] *
                  Vec3(0.0, 0.0, alpha * xm.x() * xm.x());
    }
    EXPECT_NEAR(u_quad.x(), 0.0, 1e-12);
    EXPECT_NEAR(u_quad.z(), alpha * 0.25, 1e-12);
    const Eigen::Matrix3d* h8 = offset(*corner_row, 8);
    ASSERT_NE(h8, nullptr);
    EXPECT_NEAR((*h8)(0, 2), g, 1e-12);  // -g * dN_corner/dx = 0.05
    EXPECT_EQ(offset(*corner_row, 12), nullptr);  // no midside gradient
    std::unordered_map<int, Vec3> zero_u;
    for (int id : mids) zero_u.emplace(id, Vec3::Zero());
    std::unordered_map<int, Eigen::Matrix3d> jh;
    tiemortar::gap_rotation_jacobian(corner_row->gap_samples, zero_u, jh);
    ASSERT_EQ(jh.count(8), 1u);
    for (int c = 0; c < 3; ++c) {
        for (int d = 0; d < 3; ++d) {
            EXPECT_NEAR(jh.at(8)(c, d), (*h8)(c, d), 1e-12);
        }
    }
}

TEST(TieWeights, QuadraticMasterGapUsesCornerGradientT6) {
    // Same identification as the Q8 case, for a T6 master (S56): the scalar
    // interpolation stays T6, but the master-normal -> slave-tangential
    // coupling follows the constant T3 map of the three master corners.
    const double g = 0.05;
    const double alpha = 1e-3;
    auto t6_tri = [](double z) {
        TieFacet f;
        f.nnodes = 6;
        f.x[0] = Vec3(0.0, 0.0, z);
        f.x[1] = Vec3(1.0, 0.0, z);
        f.x[2] = Vec3(0.0, 1.0, z);
        f.x[3] = Vec3(0.5, 0.0, z);
        f.x[4] = Vec3(0.5, 0.5, z);
        f.x[5] = Vec3(0.0, 0.5, z);
        return f;
    };
    const TieFacet sl = t6_tri(g);
    const TieFacet ma = t6_tri(0.0);
    const std::array<int, 8> sids = {0, 1, 2, 3, 4, 5, -1, -1};
    const std::array<int, 8> mids = {8, 9, 10, 11, 12, 13, -1, -1};
    const auto w = tiemortar::assemble_tie_weights({sl}, {sids}, {ma}, {mids},
                                                   7, 0.1, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), 6u);
    std::vector<Vec3> xyz(14);
    for (int i = 0; i < 6; ++i) {
        xyz[static_cast<size_t>(i)] = sl.x[static_cast<size_t>(i)];
        xyz[static_cast<size_t>(8 + i)] = ma.x[static_cast<size_t>(i)];
    }
    auto offset = [](const tiemortar::TieWeightRow& r,
                     int id) -> const Eigen::Matrix3d* {
        for (size_t i = 0; i < r.offset_masters.size(); ++i) {
            if (r.offset_masters[i] == id) return &r.offset_weights[i];
        }
        return nullptr;
    };
    for (const auto& row : w.rows) {
        // Linear normal field: both the T6 and the corner-T3 gradient give
        // -g * alpha, so this only checks the assembled row is consistent.
        Vec3 u_lin = Vec3::Zero();
        for (size_t j = 0; j < row.masters.size(); ++j) {
            const Vec3& xm = xyz[static_cast<size_t>(row.masters[j])];
            u_lin += row.weights[j] * Vec3(0.0, 0.0, alpha * xm.x());
        }
        for (size_t j = 0; j < row.offset_masters.size(); ++j) {
            const Vec3& xm = xyz[static_cast<size_t>(row.offset_masters[j])];
            u_lin += row.offset_weights[j] * Vec3(0.0, 0.0, alpha * xm.x());
        }
        EXPECT_NEAR(u_lin.x(), -g * alpha, 1e-12) << "slave=" << row.slave;
        EXPECT_NEAR(u_lin.z(), alpha * xyz[static_cast<size_t>(row.slave)].x(),
                    1e-12)
            << "slave=" << row.slave;
    }
    const tiemortar::TieWeightRow* corner_row = nullptr;
    for (const auto& row : w.rows) {
        if (row.slave == 0) corner_row = &row;
    }
    ASSERT_NE(corner_row, nullptr);
    // Quadratic normal field: the constant T3 map of x^2 has gradient 1, so
    // the corner keeps -g * alpha. The T6 gradient of the same field vanishes
    // at this corner and would give 0.
    Vec3 u_quad = Vec3::Zero();
    for (size_t j = 0; j < corner_row->masters.size(); ++j) {
        const Vec3& xm = xyz[static_cast<size_t>(corner_row->masters[j])];
        u_quad += corner_row->weights[j] *
                  Vec3(0.0, 0.0, alpha * xm.x() * xm.x());
    }
    for (size_t j = 0; j < corner_row->offset_masters.size(); ++j) {
        const Vec3& xm =
            xyz[static_cast<size_t>(corner_row->offset_masters[j])];
        u_quad += corner_row->offset_weights[j] *
                  Vec3(0.0, 0.0, alpha * xm.x() * xm.x());
    }
    EXPECT_NEAR(u_quad.x(), -g * alpha, 1e-12);
    EXPECT_NEAR(u_quad.z(), 0.0, 1e-12);
    const Eigen::Matrix3d* h8 = offset(*corner_row, 8);
    ASSERT_NE(h8, nullptr);
    EXPECT_NEAR((*h8)(0, 2), g, 1e-12);  // -g * dN_corner/dx = 0.05
    EXPECT_EQ(offset(*corner_row, 11), nullptr);  // no midside gradient
}

TEST(TieWeights, SlantedT6CandidateSelectionIsTranslationInvariant) {
    // |n.x| = 0.6 > 0.1 makes the T6 intersection permute its nodes to
    // (y,z,x). The signed projection distance ranked by the candidate loop is
    // a dot product in the model frame (t6_single_seed.py reconstructs it from
    // the unpermuted nodes), so an identical interface translated in space
    // must keep the same master facet: otherwise the distance is biased by
    // q . (n - swap(n)) and the farther parallel master can win.
    const Vec3 n(0.6, 0.0, 0.8);
    const Vec3 e1(0.8, 0.0, -0.6);  // n . e1 = 0, e1 x e2 = n
    const Vec3 e2(0.0, 1.0, 0.0);
    auto tri = [&](const Vec3& o) {
        TieFacet f;
        f.nnodes = 6;
        f.x[0] = o;
        f.x[1] = o + 1e-3 * e1;
        f.x[2] = o + 1e-3 * e2;
        f.x[3] = o + 0.5e-3 * e1;
        f.x[4] = o + 0.5e-3 * (e1 + e2);
        f.x[5] = o + 0.5e-3 * e2;
        return f;
    };
    // Two parallel masters cover the whole slave projection: 0.02 behind and
    // 0.10 behind. Both fit the 0.2 screen, so only the gap ranking decides.
    auto run = [&](const Vec3& at) {
        const std::array<int, 8> sids = {0, 1, 2, 3, 4, 5, -1, -1};
        const std::array<int, 8> near_ids = {8, 9, 10, 11, 12, 13, -1, -1};
        const std::array<int, 8> far_ids = {16, 17, 18, 19, 20, 21, -1, -1};
        return tiemortar::assemble_tie_weights(
            {tri(at)}, {sids}, {tri(at - 0.02 * n), tri(at - 0.10 * n)},
            {near_ids, far_ids}, 7, 0.2, true);
    };
    const TieWeights w_a = run(Vec3(1.0, 0.0, 0.0));
    const TieWeights w_b = run(Vec3(-1.0, 0.0, 0.0));
    ASSERT_TRUE(w_a.error.empty()) << w_a.error;
    ASSERT_TRUE(w_b.error.empty()) << w_b.error;
    auto coupling = [](const TieWeights& w) {
        std::map<std::pair<int, int>, double> out;
        for (const auto& row : w.rows) {
            for (size_t j = 0; j < row.masters.size(); ++j) {
                out[{row.slave, row.masters[j]}] += row.weights[j];
            }
            for (size_t j = 0; j < row.offset_masters.size(); ++j) {
                out[{row.slave, row.offset_masters[j]}] +=
                    row.offset_weights[j].norm();
            }
        }
        return out;
    };
    const auto ca = coupling(w_a);
    const auto cb = coupling(w_b);
    ASSERT_FALSE(ca.empty());
    ASSERT_EQ(ca.size(), cb.size());
    for (const auto& [key, value] : ca) {
        EXPECT_GE(key.second, 8) << "farther master " << key.second
                                 << " selected";
        EXPECT_LT(key.second, 14) << "farther master " << key.second
                                  << " selected";
        const auto it = cb.find(key);
        ASSERT_NE(it, cb.end()) << "master " << key.second;
        EXPECT_NEAR(value, it->second, 1e-9) << "master " << key.second;
    }
}

TEST(TieWeights, T6DistantParallelMasterDoesNotCompleteCoverage) {
    // The slave triangle is tiled by a nearby master (gap 0.05) on its left
    // part and a distant parallel master (gap 0.35) on its right part. The
    // distant facet is outside the padded 3D screen, so the right-hand samples
    // have no candidate and the interface must be rejected; without the screen
    // they are tied across a gap far beyond the tolerance and the coverage
    // check reports a complete interface.
    auto t6 = [](const Vec3& a, const Vec3& b, const Vec3& c) {
        TieFacet f;
        f.nnodes = 6;
        f.x[0] = a;
        f.x[1] = b;
        f.x[2] = c;
        f.x[3] = 0.5 * (a + b);
        f.x[4] = 0.5 * (b + c);
        f.x[5] = 0.5 * (c + a);
        return f;
    };
    const TieFacet sl = t6(Vec3(0.0, 0.0, 0.05), Vec3(1.0, 0.0, 0.05),
                           Vec3(0.0, 1.0, 0.05));
    const TieFacet near_m = t6(Vec3(0.0, 0.0, 0.0), Vec3(0.6, 0.0, 0.0),
                               Vec3(0.0, 1.0, 0.0));
    const TieFacet far_m = t6(Vec3(0.6, 0.0, -0.3), Vec3(1.0, 0.0, -0.3),
                              Vec3(0.0, 1.0, -0.3));
    const std::array<int, 8> sids = {0, 1, 2, 3, 4, 5, -1, -1};
    const std::array<int, 8> near_ids = {8, 9, 10, 11, 12, 13, -1, -1};
    const std::array<int, 8> far_ids = {16, 17, 18, 19, 20, 21, -1, -1};
    const auto w = tiemortar::assemble_tie_weights(
        {sl}, {sids}, {near_m, far_m}, {near_ids, far_ids}, 7, 0.1, true);
    EXPECT_FALSE(w.error.empty());
    EXPECT_EQ(w.error, "equal_weight sample has no master facet");
}

// ---------------------------------------------------------------------------
// Nonlinear retained-gap coupling (NLGEOM deformed-normal form)
// ---------------------------------------------------------------------------
// Helper: gap-rotation samples of the s41 fixture rows plus the master
// displacement lookup by fixture node id.
struct S41GapRows {
    TieWeights weights;
    std::map<int, Vec3> xyz;  // fixture node id -> reference position
};

S41GapRows s41_gap_rows() {
    const auto nodes = s41fixture::nodes();
    const auto sf = s41fixture::slave_faces();
    const auto mf = s41fixture::master_faces();
    auto facets = [&](const auto& faces) {
        std::vector<Facet> result;
        for (const auto& conn : faces) {
            Facet f;
            f.nnodes = kQuad;
            for (int i = 0; i < 4; ++i) f.x[static_cast<size_t>(i)] = nodes.at(conn[static_cast<size_t>(i)]);
            result.push_back(f);
        }
        return result;
    };
    S41GapRows out;
    out.weights = tiemortar::assemble_tie_weights(facets(sf), sf, facets(mf), mf,
                                                  7, 0.5, true);
    for (const auto& [id, x] : nodes) out.xyz.emplace(id, x);
    return out;
}

// The Jacobian of the nonlinear retained-gap offset at u = 0 must reproduce
// the independently measured Abaqus fixed coupling (W + H) exactly: the
// nonlinear constraint degenerates to the small-deformation form.
TEST(GapRotation, JacobianAtZeroMatchesMeasuredS41Coupling) {
    const auto data = s41_gap_rows();
    ASSERT_TRUE(data.weights.error.empty()) << data.weights.error;
    ASSERT_EQ(data.weights.rows.size(), s41fixture::slave_ids.size());
    const std::unordered_map<int, Vec3> zero_u;
    for (const auto& row : data.weights.rows) {
        ASSERT_FALSE(row.gap_samples.empty());
        std::unordered_map<int, Eigen::Matrix3d> jh;
        tiemortar::gap_rotation_jacobian(row.gap_samples, zero_u, jh);
        const auto si = std::find(s41fixture::slave_ids.begin(),
                                  s41fixture::slave_ids.end(), row.slave);
        ASSERT_NE(si, s41fixture::slave_ids.end());
        const auto a = static_cast<size_t>(si - s41fixture::slave_ids.begin());
        auto master_index = [&](int node) {
            const auto bi = std::find(s41fixture::master_ids.begin(),
                                      s41fixture::master_ids.end(), node);
            EXPECT_NE(bi, s41fixture::master_ids.end());
            return static_cast<size_t>(bi - s41fixture::master_ids.begin());
        };
        double coef[3][9][3] = {};
        for (size_t j = 0; j < row.masters.size(); ++j) {
            const size_t b = master_index(row.masters[j]);
            for (int c = 0; c < 3; ++c) coef[c][b][c] += row.weights[j];
        }
        for (size_t j = 0; j < row.offset_masters.size(); ++j) {
            const size_t b = master_index(row.offset_masters[j]);
            for (int c = 0; c < 3; ++c)
                for (int d = 0; d < 3; ++d)
                    coef[c][b][d] += row.offset_weights[j](c, d);
        }
        // Jacobian support == offset support; merge into the same table.
        for (const auto& [node, j] : jh) {
            const size_t b = master_index(node);
            for (int c = 0; c < 3; ++c)
                for (int d = 0; d < 3; ++d)
                    coef[c][b][d] += j(c, d);
        }
        for (size_t b = 0; b < s41fixture::master_ids.size(); ++b)
            for (int c = 0; c < 3; ++c)
                for (int d = 0; d < 3; ++d)
                    EXPECT_NEAR(coef[c][b][d], s41fixture::coeffs[a][c][b][d], 1e-12)
                        << "slave=" << row.slave << " c=" << c
                        << " master=" << s41fixture::master_ids[b] << " d=" << d;
    }
}

// Objectivity: a rigid motion of the master body must map to the same rigid
// motion of the tied slave nodes, for ANY finite rotation (the retained gap
// vector follows the deformed master normal) and any translation.
TEST(GapRotation, RigidBodyMotionIsReproducedExactly) {
    const auto data = s41_gap_rows();
    ASSERT_TRUE(data.weights.error.empty()) << data.weights.error;
    const Eigen::Matrix3d R = Eigen::AngleAxisd(
        0.7, Eigen::Vector3d(0.3, 0.5, 0.8).normalized()).toRotationMatrix();
    const Vec3 translation(0.11, -0.07, 0.23);
    std::unordered_map<int, Vec3> u_master;
    for (int id : s41fixture::master_ids) {
        u_master.emplace(id, R * data.xyz.at(id) + translation - data.xyz.at(id));
    }
    for (const auto& row : data.weights.rows) {
        Vec3 expected = R * data.xyz.at(row.slave) + translation -
                        data.xyz.at(row.slave);
        Vec3 actual = Vec3::Zero();
        for (size_t j = 0; j < row.masters.size(); ++j) {
            actual += row.weights[j] * u_master.at(row.masters[j]);
        }
        actual += tiemortar::gap_rotation_offset(row.gap_samples, u_master);
        EXPECT_LT((actual - expected).norm(), 1e-11) << "slave=" << row.slave;
    }
}

// The offset is the first-order expansion seed: dh/du at zero equals the
// fixed H (covered above); at a finite state the Jacobian must still match
// the finite difference of the offset.
TEST(GapRotation, JacobianMatchesFiniteDifferenceAtFiniteState) {
    const auto data = s41_gap_rows();
    ASSERT_TRUE(data.weights.error.empty()) << data.weights.error;
    std::unordered_map<int, Vec3> u;
    int seed = 7;
    auto rand = [&seed]() {
        seed = seed * 1103515245 + 12345;
        return static_cast<double>((seed >> 16) & 0x7FFF) / 32768.0 - 0.5;
    };
    for (int id : s41fixture::master_ids) {
        u.emplace(id, Vec3(rand(), rand(), rand()) * 0.05);
    }
    const double eps = 1e-6;
    std::unordered_map<int, Eigen::Matrix3d> jh;
    tiemortar::gap_rotation_jacobian(data.weights.rows[3].gap_samples, u, jh);
    for (const auto& [node, j] : jh) {
        for (int d = 0; d < 3; ++d) {
            auto up = u, um = u;
            up[node][d] += eps;
            um[node][d] -= eps;
            const Vec3 fd = (tiemortar::gap_rotation_offset(
                                 data.weights.rows[3].gap_samples, up) -
                             tiemortar::gap_rotation_offset(
                                 data.weights.rows[3].gap_samples, um)) /
                            (2.0 * eps);
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(j(c, d), fd[c], 1e-8 * (1.0 + std::abs(j(c, d))))
                    << "node=" << node << " c=" << c << " d=" << d;
            }
        }
    }
}

// The consistent-tangent curvature term must match the finite-difference
// second directional derivative of the offset.
TEST(GapRotation, CurvatureMatchesFiniteDifference) {
    const auto data = s41_gap_rows();
    ASSERT_TRUE(data.weights.error.empty()) << data.weights.error;
    const auto& samples = data.weights.rows[5].gap_samples;
    std::unordered_map<int, Vec3> u;
    int seed = 11;
    auto rand = [&seed]() {
        seed = seed * 1103515245 + 12345;
        return static_cast<double>((seed >> 16) & 0x7FFF) / 32768.0 - 0.5;
    };
    for (int id : s41fixture::master_ids) {
        u.emplace(id, Vec3(rand(), rand(), rand()) * 0.05);
    }
    // Random displacement direction fields over all master nodes.
    std::unordered_map<int, Vec3> v, wdir;
    for (int id : s41fixture::master_ids) {
        v.emplace(id, Vec3(rand(), rand(), rand()));
        wdir.emplace(id, Vec3(rand(), rand(), rand()));
    }
    const Vec3 r(0.37, -0.21, 0.9);  // arbitrary slave residual weighting
    std::map<std::pair<int, int>, Eigen::Matrix3d> g;
    tiemortar::gap_rotation_curvature(samples, u, r, g);
    // Reference: d2/dsdt of r . h(u + s v + t w) at s = t = 0 (the curvature
    // blocks already carry the r weighting, so the contraction is a scalar).
    const double eps = 1e-4;
    auto dot = [&](const std::unordered_map<int, Vec3>& state) {
        return r.dot(tiemortar::gap_rotation_offset(samples, state));
    };
    auto shifted = [&](double s, double t) {
        auto us = u;
        for (int id : s41fixture::master_ids) us[id] += s * v.at(id) + t * wdir.at(id);
        return dot(us);
    };
    const double fd2 =
        (shifted(eps, eps) - shifted(eps, -eps) - shifted(-eps, eps) +
         shifted(-eps, -eps)) /
        (4.0 * eps * eps);
    double scalar = 0.0;
    for (const auto& [pair, block] : g) {
        for (int d = 0; d < 3; ++d) {
            for (int f = 0; f < 3; ++f) {
                scalar += block(d, f) * v.at(pair.first)[d] *
                          wdir.at(pair.second)[f];
            }
        }
    }
    EXPECT_NEAR(scalar, fd2, 1e-7 * (1.0 + std::abs(fd2)));
}

// ---------------------------------------------------------------------------
// Runtime (dof-space) glue: tiegap::build conversion, nonlinear enforcement
// and the state-dependent elimination rows.
// ---------------------------------------------------------------------------

// One slave facet (z = 0.05) over one master facet (z = 0), fixture node id
// i mapped to entt::entity{i + 1} and dofs [3i, 3i+2].
struct GapRuntimeFixture {
    entt::registry registry;
    DofMap dof_map;
    TieWeights weights;
    std::map<int, Vec3> xyz;                       // fixture id -> position
    std::unordered_map<int, entt::entity> entity;  // fixture id -> entity

    GapRuntimeFixture() {
        const Facet sl = rect_facet(0, 0, 1, 1, 0.05);
        const Facet m = rect_facet(0, 0, 1, 1, 0.0);
        weights = tiemortar::assemble_tie_weights(
            {sl}, {{0, 1, 2, 3}}, {m}, {{4, 5, 6, 7}}, 7, 1.0, true);
        xyz = {{0, sl.x[0]}, {1, sl.x[1]}, {2, sl.x[2]}, {3, sl.x[3]},
               {4, m.x[0]}, {5, m.x[1]}, {6, m.x[2]}, {7, m.x[3]}};
        for (const auto& [id, x] : xyz) {
            const entt::entity e = static_cast<entt::entity>(id + 1);
            entity.emplace(id, e);
            registry.create(e);
        }
        dof_map.node_to_dof_index.assign(16, -1);
        for (const auto& [id, e] : entity) {
            dof_map.node_to_dof_index[static_cast<size_t>(e)] = 3 * id;
        }
        dof_map.num_total_dofs = 24;
        // Materialize the assembled rows with entity-keyed samples.
        TieMortarData tie;
        tie.ctid = 1;
        for (const auto& row : weights.rows) {
            TieMortarData::Row r;
            r.slave_node = entity.at(row.slave);
            for (size_t j = 0; j < row.masters.size(); ++j) {
                r.master_nodes.push_back(entity.at(row.masters[j]));
                r.weights.push_back(row.weights[j]);
            }
            for (size_t j = 0; j < row.offset_masters.size(); ++j) {
                r.offset_master_nodes.push_back(entity.at(row.offset_masters[j]));
                r.offset_weights.push_back(row.offset_weights[j]);
            }
            for (const auto& gs : row.gap_samples) {
                TieGapSample sample;
                sample.nmaster = gs.nmaster;
                for (int b = 0; b < gs.nmaster; ++b) {
                    sample.master_nodes[static_cast<size_t>(b)] =
                        entity.at(gs.master_nodes[static_cast<size_t>(b)]);
                    sample.dn1[static_cast<size_t>(b)] = gs.dn1[static_cast<size_t>(b)];
                    sample.dn2[static_cast<size_t>(b)] = gs.dn2[static_cast<size_t>(b)];
                }
                for (size_t b = static_cast<size_t>(gs.nmaster); b < 4; ++b) {
                    sample.master_nodes[b] = entt::null;
                }
                sample.beta = gs.beta;
                sample.e1 = gs.e1;
                sample.e2 = gs.e2;
                r.gap_samples.push_back(std::move(sample));
            }
            tie.rows.push_back(std::move(r));
        }
        TieMortarCollection collection;
        collection.ties.push_back(std::move(tie));
        registry.ctx().emplace<TieMortarCollection>(std::move(collection));
    }
};

TEST(TieGapRuntime, BuildPreservesSamplesAndWeights) {
    GapRuntimeFixture fx;
    const tiegap::Data data = tiegap::build(fx.registry, fx.dof_map, {});
    ASSERT_EQ(data.rows.size(), fx.weights.rows.size());
    ASSERT_EQ(data.is_constrained.size(), 24u);
    for (size_t i = 0; i < data.rows.size(); ++i) {
        const auto& row = data.rows[i];
        const auto& src = fx.weights.rows[i];
        for (int c = 0; c < 3; ++c) {
            EXPECT_EQ(row.slave_dofs[static_cast<size_t>(c)], 3 * src.slave + c);
            ASSERT_EQ(row.w[static_cast<size_t>(c)].size(), src.masters.size());
            for (size_t j = 0; j < row.w[static_cast<size_t>(c)].size(); ++j) {
                EXPECT_EQ(row.w[static_cast<size_t>(c)][j].first,
                          3 * src.masters[j] + c);
                EXPECT_NEAR(row.w[static_cast<size_t>(c)][j].second,
                            src.weights[j], 0.0);
            }
        }
        ASSERT_EQ(row.samples.size(), src.gap_samples.size());
        for (size_t q = 0; q < row.samples.size(); ++q) {
            EXPECT_EQ(row.samples[q].nmaster, src.gap_samples[q].nmaster);
            for (int b = 0; b < row.samples[q].nmaster; ++b) {
                EXPECT_EQ(row.samples[q].master_nodes[static_cast<size_t>(b)],
                          fx.entity.at(src.gap_samples[q].master_nodes[static_cast<size_t>(b)]));
                EXPECT_EQ(row.samples[q].dn1[static_cast<size_t>(b)],
                          src.gap_samples[q].dn1[static_cast<size_t>(b)]);
                EXPECT_EQ(row.samples[q].dn2[static_cast<size_t>(b)],
                          src.gap_samples[q].dn2[static_cast<size_t>(b)]);
            }
            EXPECT_EQ(row.samples[q].beta, src.gap_samples[q].beta);
        }
    }
}

TEST(TieGapRuntime, EnforceRowsMatchesDirectEvaluation) {
    GapRuntimeFixture fx;
    const tiegap::Data data = tiegap::build(fx.registry, fx.dof_map, {});
    ASSERT_FALSE(data.empty());
    Eigen::VectorXd u = Eigen::VectorXd::Zero(24);
    int seed = 3;
    auto rand = [&seed]() {
        seed = seed * 1103515245 + 12345;
        return static_cast<double>((seed >> 16) & 0x7FFF) / 32768.0 - 0.5;
    };
    // Random master displacements (dofs of fixture ids 4..7), slaves zero.
    for (int id = 4; id <= 7; ++id) {
        for (int c = 0; c < 3; ++c) {
            u[3 * id + c] = rand() * 0.05;
        }
    }
    tiegap::enforce_rows(data, u);
    // Per-row comparison against the pure int-keyed evaluation.
    for (size_t i = 0; i < data.rows.size(); ++i) {
        const auto& src = fx.weights.rows[i];
        std::unordered_map<int, Vec3> um;
        for (int id = 4; id <= 7; ++id) {
            Vec3 v;
            for (int c = 0; c < 3; ++c) v[static_cast<ptrdiff_t>(c)] = u[3 * id + c];
            um.emplace(id, v);
        }
        Vec3 expected = Vec3::Zero();
        for (size_t j = 0; j < src.masters.size(); ++j) {
            expected += src.weights[j] * um.at(src.masters[j]);
        }
        expected += tiemortar::gap_rotation_offset(src.gap_samples, um);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(u[3 * src.slave + c], expected[static_cast<ptrdiff_t>(c)], 1e-14)
                << "row=" << i << " c=" << c;
        }
    }
}

TEST(TieGapRuntime, ScalarRowsMergeWeightsAndJacobian) {
    GapRuntimeFixture fx;
    const tiegap::Data data = tiegap::build(fx.registry, fx.dof_map, {});
    ASSERT_FALSE(data.empty());
    Eigen::VectorXd u = Eigen::VectorXd::Zero(24);
    int seed = 5;
    auto rand = [&seed]() {
        seed = seed * 1103515245 + 12345;
        return static_cast<double>((seed >> 16) & 0x7FFF) / 32768.0 - 0.5;
    };
    for (int id = 4; id <= 7; ++id) {
        for (int c = 0; c < 3; ++c) {
            u[3 * id + c] = rand() * 0.05;
        }
    }
    // Base rows: same-component W only (fixed H would be part of them in the
    // solver; the merged result must contain it either way via the Jacobian).
    std::vector<tiemortar::TieRow> base;
    for (const auto& src : fx.weights.rows) {
        for (int c = 0; c < 3; ++c) {
            tiemortar::TieRow r;
            r.slave = 3 * src.slave + c;
            for (size_t j = 0; j < src.masters.size(); ++j) {
                r.masters.emplace_back(3 * src.masters[j] + c, src.weights[j]);
            }
            base.push_back(r);
        }
    }
    const auto rows = tiegap::scalar_rows(data, u, base);
    ASSERT_EQ(rows.size(), base.size());
    // Bisect: the entity-keyed Jacobian must equal the int-keyed one.
    {
        const auto& row = data.rows[0];
        const auto& src = fx.weights.rows[0];
        const auto um_runtime = tiegap::detail::gather_displacements(row, u);
        std::unordered_map<entt::entity, Eigen::Matrix3d> jh_runtime;
        tiemortar::gap_rotation_jacobian(row.samples, um_runtime, jh_runtime);
        std::unordered_map<int, Vec3> um_ref;
        for (int id = 4; id <= 7; ++id) {
            Vec3 v;
            for (int cc = 0; cc < 3; ++cc) v[static_cast<ptrdiff_t>(cc)] = u[3 * id + cc];
            um_ref.emplace(id, v);
        }
        std::unordered_map<int, Eigen::Matrix3d> jh_ref;
        tiemortar::gap_rotation_jacobian(src.gap_samples, um_ref, jh_ref);
        ASSERT_EQ(jh_runtime.size(), jh_ref.size());
        for (const auto& [node, j] : jh_runtime) {
            const int id = static_cast<int>(node) - 1;
            const auto& jr = jh_ref.at(id);
            EXPECT_LT((j - jr).cwiseAbs().maxCoeff(), 1e-14)
                << "node=" << id << " runtime j=\n"
                << j << "\nreference j=\n" << jr;
        }
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& src = fx.weights.rows[i / 3];
        const int c = static_cast<int>(i % 3);
        // Independent reference: W weights plus the pure-function Jacobian.
        std::unordered_map<int, Vec3> um;
        for (int id = 4; id <= 7; ++id) {
            Vec3 v;
            for (int cc = 0; cc < 3; ++cc) v[static_cast<ptrdiff_t>(cc)] = u[3 * id + cc];
            um.emplace(id, v);
        }
        std::unordered_map<int, Eigen::Matrix3d> jh;
        tiemortar::gap_rotation_jacobian(src.gap_samples, um, jh);
        std::map<int, double> expected;
        for (size_t j = 0; j < src.masters.size(); ++j) {
            expected[3 * src.masters[j] + c] += src.weights[j];
        }
        for (const auto& [node, j] : jh) {
            for (int d = 0; d < 3; ++d) {
                expected[3 * node + d] += j(static_cast<ptrdiff_t>(c),
                                            static_cast<ptrdiff_t>(d));
            }
        }
        std::map<int, double> actual;
        for (const auto& [md, wgt] : rows[i].masters) {
            actual[md] += wgt;
        }
        ASSERT_EQ(actual.size(), expected.size());
        for (const auto& [md, wgt] : expected) {
            EXPECT_NEAR(actual[md], wgt, 1e-14) << "row=" << i << " dof=" << md;
        }
    }
}

TEST(TieWeights, Quad49SupportsPartialCoverage) {
    // s64_1 scope: only the covered part contributes, and the rows still
    // reproduce a linear field (here: the node coordinates).
    const Facet s = rect_facet(0, 0, 1, 1, 0);
    const Facet m = rect_facet(0, 0, 0.8, 1, 0);
    const auto w = tiemortar::assemble_tie_weights({s}, {{0,1,2,3}},
                                                   {m}, {{4,5,6,7}}, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), 4u);
    const std::map<int, Vec3> master_xyz = {
        {4, m.x[0]}, {5, m.x[1]}, {6, m.x[2]}, {7, m.x[3]}};
    for (const auto& row : w.rows) {
        double sum = 0.0;
        Vec3 x = Vec3::Zero();
        for (size_t j = 0; j < row.masters.size(); ++j) {
            sum += row.weights[j];
            x += row.weights[j] * master_xyz.at(row.masters[j]);
        }
        EXPECT_NEAR(sum, 1.0, 1e-12) << "slave=" << row.slave;
        EXPECT_NEAR(x.x(), s.x[static_cast<size_t>(row.slave)].x(), 1e-12)
            << "slave=" << row.slave;
        EXPECT_NEAR(x.y(), s.x[static_cast<size_t>(row.slave)].y(), 1e-12)
            << "slave=" << row.slave;
    }
    // No coverage at all stays an error.
    const Facet far = rect_facet(5, 0, 6, 1, 0);
    const auto none = tiemortar::assemble_tie_weights({s}, {{0,1,2,3}},
                                                      {far}, {{4,5,6,7}}, 7, 0.0, true);
    EXPECT_FALSE(none.error.empty());
}

TEST(TieWeights, Quad49ClippedButUnsampledCoverageIsUntied) {
    // A master sliver (x in [0, 0.01]) clips a nonzero overlap out of the
    // unit slave face, yet none of the 49 samples falls inside it. The
    // clipped mass must not produce master-less rows: the facet is untied
    // while the neighbouring covered facet keeps its rows.
    const Facet covered = rect_facet(0, 0, 1, 1, 0);
    const Facet sliver = rect_facet(2, 0, 3, 1, 0);
    const Facet m_full = rect_facet(0, 0, 1, 1, 0);
    const Facet m_sliver = rect_facet(2, 0, 2.01, 1, 0);
    const auto w = tiemortar::assemble_tie_weights(
        {covered, sliver}, {{0, 1, 2, 3}, {4, 5, 6, 7}},
        {m_full, m_sliver}, {{8, 9, 10, 11}, {12, 13, 14, 15}}, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), 4u);
    std::vector<int> untied = w.untied;
    std::sort(untied.begin(), untied.end());
    EXPECT_EQ(untied, (std::vector<int>{4, 5, 6, 7}));
    for (const auto& row : w.rows) {
        EXPECT_FALSE(row.masters.empty()) << "slave=" << row.slave;
    }
}

TEST(TieWeights, Quad49RankDeficientSampleMassIsUntied) {
    // A master patch containing only the centre sample makes the sampled
    // mass rank one. No local dual transform exists, so the facet must not
    // fall back to the clipped diagonal.
    const Facet covered = rect_facet(0, 0, 1, 1, 0);
    const Facet patch = rect_facet(2, 0, 3, 1, 0);
    const Facet m_full = rect_facet(0, 0, 1, 1, 0);
    const Facet m_patch = rect_facet(2.495, 0.495, 2.505, 0.505, 0);
    const auto w = tiemortar::assemble_tie_weights(
        {covered, patch}, {{0, 1, 2, 3}, {4, 5, 6, 7}},
        {m_full, m_patch}, {{8, 9, 10, 11}, {12, 13, 14, 15}}, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), 4u);
    std::vector<int> untied = w.untied;
    std::sort(untied.begin(), untied.end());
    EXPECT_EQ(untied, (std::vector<int>{4, 5, 6, 7}));
}

TEST(TieWeights, EqualWeightSelectsRulePerSlaveFacetWithMixedMastersAndGap) {
    Facet tri;
    tri.nnodes = 3;
    tri.x[0] = Vec3(0,0,.05); tri.x[1] = Vec3(1,0,.05); tri.x[2] = Vec3(0,1,.05);
    const Facet quad = rect_facet(2,0,3,1,.05);
    const Facet master_quad = rect_facet(0,0,1,1,0);
    Facet m1, m2;
    m1.nnodes = m2.nnodes = 3;
    m1.x[0] = Vec3(2,0,0); m1.x[1] = Vec3(3,0,0); m1.x[2] = Vec3(3,1,0);
    m2.x[0] = Vec3(2,0,0); m2.x[1] = Vec3(3,1,0); m2.x[2] = Vec3(2,1,0);
    const auto w = tiemortar::assemble_tie_weights(
        {tri,quad}, {{0,1,2,-1},{3,4,5,6}},
        {master_quad,m1,m2}, {{7,8,9,10},{11,12,13,-1},{11,13,14,-1}}, 7,.1,true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    ASSERT_EQ(w.rows.size(), 7);
    const std::vector<Vec3> xyz = {
        tri.x[0],tri.x[1],tri.x[2],quad.x[0],quad.x[1],quad.x[2],quad.x[3],
        master_quad.x[0],master_quad.x[1],master_quad.x[2],master_quad.x[3],
        m1.x[0],m1.x[1],m1.x[2],m2.x[2]};
    for (const auto& row : w.rows) {
        double sum = 0.0;
        Vec3 mapped = Vec3::Zero();
        for (size_t j = 0; j < row.masters.size(); ++j) {
            sum += row.weights[j];
            mapped += row.weights[j] * xyz[row.masters[j]];
        }
        EXPECT_NEAR(sum, 1.0, 1e-12);
        EXPECT_NEAR(mapped.x(), xyz[row.slave].x(), 1e-12);
        EXPECT_NEAR(mapped.y(), xyz[row.slave].y(), 1e-12);
    }
}

// A general planar quad master (corner moved off parallelogram) that fully
// covers the slave facet is now supported: Newton inversion of the master's
// own bilinear map, complete rows, unit row sums (s42 rule).
TEST(TieWeights, Quad49AcceptsNonParallelogramMaster) {
    Facet s = rect_facet(0, 0, 1, 1, 0);
    Facet m = rect_facet(0, 0, 1, 1, 0);
    m.x[2] = Vec3(1.1, 1.0, 0.0);  // corner moved: not a parallelogram
    const auto w = tiemortar::assemble_tie_weights({s}, {{0,1,2,3}},
                                                   {m}, {{4,5,6,7}}, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty());
    ASSERT_EQ(w.rows.size(), 4u);
    for (const auto& row : w.rows) {
        double sum = 0.0;
        for (double wi : row.weights) sum += wi;
        EXPECT_NEAR(sum, 1.0, 1e-12);
    }
}

// ===========================================================================
// 2. Weight assembly
// ===========================================================================

TEST(TieWeights, MatchedGridDegeneratesToIdentity) {
    const std::vector<Facet> slave_facets = {
        rect_facet(0.0, 0.0, 0.5, 1.0, 0.0), rect_facet(0.5, 0.0, 1.0, 1.0, 0.0)};
    const std::vector<std::array<int, 4>> slave_nodes = {
        {0, 1, 4, 3}, {1, 2, 5, 4}};
    const std::vector<Facet> master_facets = {
        rect_facet(0.0, 0.0, 0.5, 1.0, 0.0), rect_facet(0.5, 0.0, 1.0, 1.0, 0.0)};
    const std::vector<std::array<int, 4>> master_nodes = {
        {10, 11, 14, 13}, {11, 12, 15, 14}};

    const TieWeights w = tiemortar::assemble_tie_weights(
        slave_facets, slave_nodes, master_facets, master_nodes, 7);

    ASSERT_EQ(w.rows.size(), 6u);
    ASSERT_EQ(w.untied.size(), 0u);
    for (const auto& row : w.rows) {
        ASSERT_EQ(row.masters.size(), 1u);
        EXPECT_EQ(row.masters[0], 10 + row.slave);  // coincident node numbering
        EXPECT_NEAR(row.weights[0], 1.0, 1e-12);
        EXPECT_NEAR(row.offdiag_mass, 0.0, 1e-12);
    }
}

TEST(TieWeights, RefinedSlaveMatchesIndependentReference) {
    const std::vector<Facet> slave_facets = {
        rect_facet(0.0, 0.0, 0.5, 1.0, 0.0), rect_facet(0.5, 0.0, 1.0, 1.0, 0.0)};
    const std::vector<std::array<int, 4>> slave_nodes = {
        {0, 1, 4, 3}, {1, 2, 5, 4}};
    const std::vector<Vec3> slave_pos = {
        Vec3(0, 0, 0), Vec3(0.5, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0),
        Vec3(0.5, 1, 0), Vec3(1, 1, 0)};
    const std::vector<Facet> master_facets = {rect_facet(0.0, 0.0, 1.0, 1.0, 0.0)};
    const std::vector<std::array<int, 4>> master_nodes = {{10, 11, 12, 13}};

    const TieWeights w = tiemortar::assemble_tie_weights(
        slave_facets, slave_nodes, master_facets, master_nodes, 7);
    ASSERT_EQ(w.rows.size(), 6u);
    ASSERT_EQ(w.untied.size(), 0u);

    const auto ref = reference_weights(
        slave_facets, slave_nodes,
        RectDomain{0.0, 0.0, 1.0, 1.0, 0.0}, {10, 11, 12, 13});

    for (const auto& row : w.rows) {
        ASSERT_EQ(ref.count(row.slave), 1u);
        double sum = 0.0;
        for (size_t i = 0; i < row.masters.size(); ++i) {
            const auto it = ref.at(row.slave).find(row.masters[i]);
            ASSERT_NE(it, ref.at(row.slave).end());
            EXPECT_NEAR(row.weights[i], it->second, 1e-10)
                << "slave " << row.slave << " master " << row.masters[i];
            sum += row.weights[i];
        }
        EXPECT_NEAR(sum, 1.0, 1e-10);  // rigid translation reproduction
        // Linear reproduction of coordinates.
        double xr = 0.0, yr = 0.0;
        for (size_t i = 0; i < row.masters.size(); ++i) {
            const Vec3 mp = (row.masters[i] == 10) ? Vec3(0, 0, 0)
                            : (row.masters[i] == 11) ? Vec3(1, 0, 0)
                            : (row.masters[i] == 12) ? Vec3(1, 1, 0)
                                                     : Vec3(0, 1, 0);
            xr += row.weights[i] * mp.x();
            yr += row.weights[i] * mp.y();
        }
        EXPECT_NEAR(xr, slave_pos[static_cast<size_t>(row.slave)].x(), 1e-10);
        EXPECT_NEAR(yr, slave_pos[static_cast<size_t>(row.slave)].y(), 1e-10);
        EXPECT_NEAR(row.offdiag_mass, 0.0, 1e-10);
    }
}

TEST(TieWeights, TangentialOffsetMatchesIndependentReference) {
    const std::vector<Facet> slave_facets = {
        rect_facet(0.0, 0.0, 0.5, 1.0, 0.0), rect_facet(0.5, 0.0, 1.0, 1.0, 0.0)};
    const std::vector<std::array<int, 4>> slave_nodes = {
        {0, 1, 4, 3}, {1, 2, 5, 4}};
    const std::vector<Facet> master_facets = {
        rect_facet(-0.25, 0.0, 1.25, 1.0, 0.0)};
    const std::vector<std::array<int, 4>> master_nodes = {{10, 11, 12, 13}};

    const TieWeights w = tiemortar::assemble_tie_weights(
        slave_facets, slave_nodes, master_facets, master_nodes, 7);
    ASSERT_EQ(w.rows.size(), 6u);

    const auto ref = reference_weights(
        slave_facets, slave_nodes,
        RectDomain{-0.25, 0.0, 1.25, 1.0, 0.0}, {10, 11, 12, 13});

    for (const auto& row : w.rows) {
        for (size_t i = 0; i < row.masters.size(); ++i) {
            EXPECT_NEAR(row.weights[i], ref.at(row.slave).at(row.masters[i]), 1e-9);
        }
        double sum = 0.0;
        for (double v : row.weights) {
            sum += v;
        }
        EXPECT_NEAR(sum, 1.0, 1e-10);
        EXPECT_NEAR(row.offdiag_mass, 0.0, 1e-10);
    }
}

TEST(TieWeights, PartialCoverageFlagsOffDiagonalMass) {
    // Out of the flat/complete-coverage scope, but the diagnostic must fire.
    const std::vector<Facet> slave_facets = {rect_facet(0.0, 0.0, 1.0, 1.0, 0.0)};
    const std::vector<std::array<int, 4>> slave_nodes = {{0, 1, 2, 3}};
    const std::vector<Facet> master_facets = {rect_facet(0.5, 0.0, 1.5, 1.0, 0.0)};
    const std::vector<std::array<int, 4>> master_nodes = {{10, 11, 12, 13}};

    const TieWeights w = tiemortar::assemble_tie_weights(
        slave_facets, slave_nodes, master_facets, master_nodes, 7);
    ASSERT_FALSE(w.rows.empty());
    double max_offdiag = 0.0;
    for (const auto& row : w.rows) {
        max_offdiag = std::max(max_offdiag, row.offdiag_mass);
    }
    EXPECT_GT(max_offdiag, 1e-3);
}

// ===========================================================================
// 2.5 Mesh initialization: slave-node relocation (Section 3.4, Eq. 26)
// ===========================================================================

namespace {

// Shared id-space position array for the refined-slave setup: slaves 0..5
// (at z=gap), master 10..13 (at z=0), one non-interface node 6.
struct RelocationSetup {
    std::vector<Facet> slave_facets;
    std::vector<std::array<int, 4>> slave_nodes;
    std::vector<Facet> master_facets;
    std::vector<std::array<int, 4>> master_nodes;
    std::vector<Vec3> slave_pos;
    std::vector<Vec3> master_pos;
    std::vector<Vec3> positions;
};

RelocationSetup make_relocation_setup(double gap) {
    RelocationSetup s;
    s.slave_facets = {
        rect_facet(0.0, 0.0, 0.5, 1.0, gap), rect_facet(0.5, 0.0, 1.0, 1.0, gap)};
    s.slave_nodes = {{0, 1, 4, 3}, {1, 2, 5, 4}};
    s.slave_pos = {Vec3(0, 0, gap), Vec3(0.5, 0, gap), Vec3(1, 0, gap),
                   Vec3(0, 1, gap), Vec3(0.5, 1, gap), Vec3(1, 1, gap)};
    s.master_facets = {rect_facet(0.0, 0.0, 1.0, 1.0, 0.0)};
    s.master_nodes = {{10, 11, 12, 13}};
    s.master_pos = {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)};
    s.positions.assign(14, Vec3::Zero());
    for (int i = 0; i < 6; ++i) {
        s.positions[static_cast<size_t>(i)] = s.slave_pos[static_cast<size_t>(i)];
    }
    s.positions[6] = Vec3(7, 7, 7);  // non-interface node must stay untouched
    for (int i = 0; i < 4; ++i) {
        s.positions[static_cast<size_t>(10 + i)] = s.master_pos[static_cast<size_t>(i)];
    }
    return s;
}

}  // namespace

TEST(TieRelocation, FlatNormalGapMatchesIndependentReference) {
    // 公式验收: flat mismatched interface with a known normal gap. The
    // relocation must follow Eq. 26 with the SAME assembled weights, so the
    // adjusted coordinates land exactly on the master plane (x/y preserved
    // by linear reproduction) and satisfy X' - W X = 0.
    const double gap = 0.1;
    RelocationSetup s = make_relocation_setup(gap);
    const TieWeights w = tiemortar::assemble_tie_weights(
        s.slave_facets, s.slave_nodes, s.master_facets, s.master_nodes, 7, 0.5);
    ASSERT_EQ(w.rows.size(), 6u);
    ASSERT_EQ(w.untied.size(), 0u);

    // Weights independent of the relocation: the master is projected onto
    // the slave plane during pair integration, so they equal the zero-gap
    // reference weights.
    const auto ref = reference_weights(
        s.slave_facets, s.slave_nodes,
        RectDomain{0.0, 0.0, 1.0, 1.0, 0.0}, {10, 11, 12, 13});

    tiemortar::RelocationStats stats;
    ASSERT_TRUE(tiemortar::relocate_slave_nodes(w, s.positions, stats));
    EXPECT_EQ(stats.relocated, 6u);
    EXPECT_NEAR(stats.max_move, gap, 1e-12);

    for (const auto& row : w.rows) {
        // Same-W constraint residual: X'_A - sum_B W_AB X_B = 0.
        Vec3 interp = Vec3::Zero();
        for (size_t i = 0; i < row.masters.size(); ++i) {
            interp += row.weights[i] * s.positions[static_cast<size_t>(row.masters[i])];
        }
        EXPECT_LT((s.positions[static_cast<size_t>(row.slave)] - interp).norm(), 1e-12)
            << "slave " << row.slave;

        // Weights cross-checked against the independent reference.
        for (size_t i = 0; i < row.masters.size(); ++i) {
            EXPECT_NEAR(row.weights[i], ref.at(row.slave).at(row.masters[i]), 1e-9)
                << "slave " << row.slave << " master " << row.masters[i];
        }

        // Adjusted coordinates: gap closed, in-plane position preserved.
        const Vec3& X = s.positions[static_cast<size_t>(row.slave)];
        EXPECT_NEAR(X.x(), s.slave_pos[static_cast<size_t>(row.slave)].x(), 1e-9);
        EXPECT_NEAR(X.y(), s.slave_pos[static_cast<size_t>(row.slave)].y(), 1e-9);
        EXPECT_NEAR(X.z(), 0.0, 1e-12);
    }

    // Masters and non-interface nodes stay unchanged.
    for (int i = 0; i < 4; ++i) {
        EXPECT_LT((s.positions[static_cast<size_t>(10 + i)] -
                   s.master_pos[static_cast<size_t>(i)]).norm(), 1e-15);
    }
    EXPECT_LT((s.positions[6] - Vec3(7, 7, 7)).norm(), 1e-15);
}

TEST(TieRelocation, ZeroGapProducesNoMovement) {
    RelocationSetup s = make_relocation_setup(0.0);
    const TieWeights w = tiemortar::assemble_tie_weights(
        s.slave_facets, s.slave_nodes, s.master_facets, s.master_nodes, 7);
    ASSERT_EQ(w.rows.size(), 6u);

    const std::vector<Vec3> original = s.positions;
    tiemortar::RelocationStats stats;
    ASSERT_TRUE(tiemortar::relocate_slave_nodes(w, s.positions, stats));
    EXPECT_EQ(stats.relocated, 6u);
    EXPECT_LT(stats.max_move, 1e-14);
    for (size_t i = 0; i < original.size(); ++i) {
        EXPECT_LT((s.positions[i] - original[i]).norm(), 1e-14) << i;
    }
}

TEST(TieRelocation, InvalidRowsLeavePositionsUnmodified) {
    std::vector<Vec3> positions = {Vec3(1, 2, 3), Vec3(4, 5, 6)};
    const std::vector<Vec3> original = positions;
    tiemortar::RelocationStats stats;

    {
        TieWeights w;
        tiemortar::TieWeightRow row;
        row.slave = 0;
        w.rows.push_back(row);  // empty master row
        EXPECT_FALSE(tiemortar::relocate_slave_nodes(w, positions, stats));
    }
    {
        TieWeights w;
        tiemortar::TieWeightRow a;
        a.slave = 0;
        a.masters = {1};
        a.weights = {1.0};
        tiemortar::TieWeightRow b = a;  // duplicate slave
        w.rows = {a, b};
        EXPECT_FALSE(tiemortar::relocate_slave_nodes(w, positions, stats));
    }
    {
        TieWeights w;
        tiemortar::TieWeightRow a;
        a.slave = 0;
        a.masters = {5};  // out-of-range master id
        a.weights = {1.0};
        w.rows = {a};
        EXPECT_FALSE(tiemortar::relocate_slave_nodes(w, positions, stats));
    }
    for (size_t i = 0; i < original.size(); ++i) {
        EXPECT_LT((positions[i] - original[i]).norm(), 1e-15) << i;
    }
}

// ===========================================================================
// 3. Elimination vs saddle point on a hand-crafted SPD system
// ===========================================================================

TEST(TieElimination, AffineStaticAndHomogeneousModalProjection) {
    // u0 = 2, u3 = u0/2 + (u1 + u2)/4. Substitution in the two
    // free equilibrium equations gives 3x+y=12 and x+4y=26.
    TieRow row;
    row.slave = 3;
    row.masters = {{0, 0.5}, {1, 0.25}, {2, 0.25}};
    tiemortar::TieEliminationTransform tf;
    ASSERT_TRUE(tf.init(4, {row}, {0}));
    ASSERT_EQ(tf.nretained(), 2);
    const Eigen::MatrixXd K = Eigen::Vector4d(1, 2, 3, 16).asDiagonal();
    const Eigen::Vector4d F(0, 6, 20, 40);
    const Eigen::Vector4d offset(2, 0, 0, 1);
    const Eigen::VectorXd rhs = tf.apply_residual(F - K * offset);
    ASSERT_EQ(rhs.size(), 2);
    EXPECT_DOUBLE_EQ(rhs[0], 12);
    EXPECT_DOUBLE_EQ(rhs[1], 26);
    const auto Kr = tf.apply_tangent(to_sparse(K));
    EXPECT_DOUBLE_EQ(Kr.coeff(0, 0), 3);
    EXPECT_DOUBLE_EQ(Kr.coeff(0, 1), 1);
    EXPECT_DOUBLE_EQ(Kr.coeff(1, 0), 1);
    EXPECT_DOUBLE_EQ(Kr.coeff(1, 1), 4);
    Eigen::VectorXd u;
    ASSERT_TRUE(tiemortar::solve_with_tie_elimination(
        to_sparse(K), F, {row}, {0}, Eigen::VectorXd::Constant(1, 2), u));
    ASSERT_EQ(u.size(), 4);
    EXPECT_LT((u - Eigen::Vector4d(2, 2, 6, 3)).norm(), 1e-12);

    // Twice the kinetic energy is 3x² + 5y² + (x+y)².
    const Eigen::MatrixXd M = Eigen::Vector4d(1, 3, 5, 16).asDiagonal();
    const auto Mr = tf.apply_tangent(to_sparse(M));
    EXPECT_DOUBLE_EQ(Mr.coeff(0, 0), 4);
    EXPECT_DOUBLE_EQ(Mr.coeff(0, 1), 1);
    EXPECT_DOUBLE_EQ(Mr.coeff(1, 0), 1);
    EXPECT_DOUBLE_EQ(Mr.coeff(1, 1), 6);
    const Eigen::VectorXd mode = tf.recover_update(Eigen::Vector2d(2, 6));
    ASSERT_EQ(mode.size(), 4);
    EXPECT_DOUBLE_EQ(mode[0], 0);
    EXPECT_DOUBLE_EQ(mode[3], 2);
}

TEST(TieElimination, HandCraftedSPDMatchesSaddleSolve) {
    constexpr int ndof = 10;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);

    Eigen::MatrixXd A = Eigen::MatrixXd::NullaryExpr(ndof, ndof,
                                                     [&]() { return uni(rng); });
    Eigen::MatrixXd Q = A.householderQr().householderQ();
    Eigen::VectorXd d = Eigen::VectorXd::NullaryExpr(ndof, [&]() {
        return 0.5 + uni(rng);
    });
    const Eigen::MatrixXd K =
        Q * d.asDiagonal() * Q.transpose() + 0.5 * Eigen::MatrixXd::Identity(ndof, ndof);
    const Eigen::VectorXd F = Eigen::VectorXd::NullaryExpr(ndof, [&]() { return uni(rng); });

    std::vector<TieRow> rows;
    {
        TieRow r1;
        r1.slave = 3;
        r1.masters = {{1, 0.3}, {2, 0.7}};
        rows.push_back(r1);
        TieRow r2;
        r2.slave = 7;
        r2.masters = {{5, 1.5}, {6, -0.5}};
        rows.push_back(r2);
    }
    const std::vector<int> prescribed = {0, 9};
    const Eigen::VectorXd prescribed_vals =
        (Eigen::VectorXd(2) << 1.25, -0.75).finished();

    Eigen::VectorXd u_elim;
    ASSERT_TRUE(tiemortar::solve_with_tie_elimination(
        to_sparse(K), F, rows, prescribed, prescribed_vals, u_elim));

    const SaddleResult sad = solve_saddle(K, F, rows, prescribed, prescribed_vals);
    ASSERT_EQ(u_elim.size(), ndof);
    for (int i = 0; i < ndof; ++i) {
        EXPECT_NEAR(u_elim[i], sad.u[i], 1e-9) << "dof " << i;
    }

    // Constraint reactions: r_s = (K u - F)_s must equal -lambda_s.
    const Eigen::VectorXd r = K * u_elim - F;
    EXPECT_NEAR(r[3], -sad.lambda[0], 1e-9);
    EXPECT_NEAR(r[7], -sad.lambda[1], 1e-9);

    // Prescribed slave dof: SPC wins (row dropped, dof keeps its value).
    {
        std::vector<TieRow> rows2;
        TieRow r0;
        r0.slave = 4;
        r0.masters = {{1, 0.5}, {2, 0.5}};
        rows2.push_back(r0);
        const std::vector<int> pres = {0, 4};
        const Eigen::VectorXd vals = (Eigen::VectorXd(2) << 0.0, 0.33).finished();
        Eigen::VectorXd u2;
        ASSERT_TRUE(tiemortar::solve_with_tie_elimination(
            to_sparse(K), F, rows2, pres, vals, u2));
        EXPECT_NEAR(u2[4], 0.33, 1e-14);
    }
}

TEST(TieElimination, S65_1ChainMatchesAbaqusReduction) {
    // S65_1 dominant scalar chain, renumbered from nodes 9, 1038, 2007.
    // Abaqus 2019x PreCore cleared (9, 1038) and returned (9, 2007) with
    // the weight below in its sorted reduction map. The other coefficients
    // in the captured row had magnitude at most 2.67e-16.
    // Evidence: abaqus-research evidence/2026-12-03-s65-row9-reduction/README.md.
    constexpr int left_slave = 0;
    constexpr int intermediate = 1;
    constexpr int right_master = 2;
    constexpr double left_weight = 1.0000000000000004;
    constexpr double right_weight = 1.0;
    constexpr double reduced_weight = 1.0000000000000004;
    const std::vector<TieRow> rows = {
        {left_slave, {{intermediate, left_weight}}},
        {intermediate, {{right_master, right_weight}}},
    };

    tiemortar::TieEliminationTransform transform;
    ASSERT_TRUE(transform.init(3, rows, {}));
    ASSERT_EQ(transform.nretained(), 1);

    const Eigen::VectorXd u = transform.recover_update(Eigen::VectorXd::Ones(1));
    EXPECT_DOUBLE_EQ(u[right_master], 1.0);
    EXPECT_NEAR(u[intermediate], right_weight, 1e-14);
    EXPECT_NEAR(u[left_slave], reduced_weight, 1e-14);
    EXPECT_NEAR(u[left_slave] - left_weight * u[intermediate], 0.0, 1e-14);
}

TEST(TieElimination, TwoPathsToSameMasterAccumulate) {
    // Two chained paths reach the same terminal master dof, so the expanded
    // row must sum both contributions:
    //   a = 0.5 b + 0.5 c,  b = 0.25 d + 0.75 e,  c = 0.75 d + 0.25 e
    // is exactly a = 0.5 d + 0.5 e. Keeping the b and c rows and replacing
    // only the first row by that equivalent form must leave the whole
    // displacement vector unchanged. This locks the weight accumulation in
    // the chain substitution only; the geometric projection stays covered by
    // the Abaqus-validated weight tests above.
    constexpr int a = 0;
    constexpr int b = 1;
    constexpr int c = 2;
    constexpr int d = 3;
    constexpr int e = 4;
    constexpr int ndof = 5;

    const Eigen::MatrixXd B =
        (Eigen::MatrixXd(5, 5) << 2.0, 1.0, 0.0, 1.0, 0.0,  //
         1.0, 3.0, 1.0, 0.0, 1.0,                          //
         0.0, 1.0, 2.0, 1.0, 1.0,                          //
         1.0, 0.0, 1.0, 4.0, 1.0,                          //
         0.0, 1.0, 1.0, 1.0, 3.0)
            .finished();
    const Eigen::MatrixXd K =
        B.transpose() * B + Eigen::MatrixXd::Identity(ndof, ndof);
    const Eigen::VectorXd F =
        (Eigen::VectorXd(5) << 1.0, -0.5, 0.75, 2.0, -1.25).finished();

    const std::vector<TieRow> chained = {
        {a, {{b, 0.5}, {c, 0.5}}},
        {b, {{d, 0.25}, {e, 0.75}}},
        {c, {{d, 0.75}, {e, 0.25}}},
    };
    const std::vector<TieRow> substituted = {
        {a, {{d, 0.5}, {e, 0.5}}},
        {b, {{d, 0.25}, {e, 0.75}}},
        {c, {{d, 0.75}, {e, 0.25}}},
    };

    Eigen::VectorXd u_chained;
    Eigen::VectorXd u_substituted;
    ASSERT_TRUE(tiemortar::solve_with_tie_elimination(
        to_sparse(K), F, chained, {}, Eigen::VectorXd(), u_chained));
    ASSERT_TRUE(tiemortar::solve_with_tie_elimination(
        to_sparse(K), F, substituted, {}, Eigen::VectorXd(), u_substituted));
    ASSERT_EQ(u_chained.size(), ndof);
    ASSERT_EQ(u_substituted.size(), ndof);
    for (int i = 0; i < ndof; ++i) {
        EXPECT_NEAR(u_chained[i], u_substituted[i], 1e-12) << "dof " << i;
    }
}

// ===========================================================================
// 4./5. C3D8R patch tests
// ===========================================================================

TEST(TiePatchTest, TensionRefinedSlave) {
    // Uniaxial stress state: eps_zz = 0.002, eps_xx = eps_yy = -nu * eps_zz.
    const double eps_z = 0.002;
    const double nu = 0.25;
    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    A(0, 0) = -nu * eps_z;
    A(1, 1) = -nu * eps_z;
    A(2, 2) = eps_z;
    run_patch_test(A, Vec3(1e-9, 1e-9, 1e-9));
}

TEST(TiePatchTest, ShearRefinedSlave) {
    // Simple shear: u_x = gamma * z, sigma_xz = G * gamma.
    // The driver supplies t_z = +/- G*gamma on the x faces.
    const double gamma = 0.001;
    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    A(0, 2) = gamma;
    run_patch_test(A, Vec3(1e-9, 1e-9, 1e-9));
}

// Control experiments (no tie): merged C3D8R stacks remove tie machinery
// from the comparison. Apply the same continuum lateral tractions as in
// the tied patch test, with top/bottom displacements prescribed exactly.
struct ControlResult {
    double err[3] = {};  // max |u_c - u_exact_c| per component
};

ControlResult run_merged_control(const Eigen::Matrix3d& A) {
    PatchModel merged;
    merged.D = isotropic_D(1000.0, 0.25);
    for (int k = 0; k < 3; ++k) {
        for (const Vec3& base :
             {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)}) {
            merged.add_node(base + Vec3(0, 0, k));
        }
    }
    merged.add_hexa({0, 1, 2, 3, 4, 5, 6, 7});
    merged.add_hexa({4, 5, 6, 7, 8, 9, 10, 11});
    const Eigen::MatrixXd Km = assemble_dense(merged);
    const Eigen::VectorXd F = affine_lateral_loads(merged, A);

    std::vector<int> prescribed;
    Eigen::VectorXd pres_val;
    auto prescribe_node = [&](int n) {
        const Vec3 p = merged.pos[static_cast<size_t>(n)];
        const Vec3 ue = A * p;
        for (int c = 0; c < 3; ++c) {
            prescribed.push_back(merged.dof(n, c));
            pres_val.conservativeResize(pres_val.size() + 1);
            pres_val[pres_val.size() - 1] = ue[c];
        }
    };
    for (int n = 0; n < 4; ++n) {  // bottom (z=0)
        prescribe_node(n);
    }
    for (int n = 8; n < 12; ++n) {  // top (z=2)
        prescribe_node(n);
    }
    std::vector<char> is_pres(static_cast<size_t>(merged.ndof()), 0);
    Eigen::VectorXd u_pres = Eigen::VectorXd::Zero(merged.ndof());
    for (size_t i = 0; i < prescribed.size(); ++i) {
        is_pres[static_cast<size_t>(prescribed[i])] = 1;
        u_pres[prescribed[i]] = pres_val[i];
    }
    std::vector<int> free_dofs;
    for (int d = 0; d < merged.ndof(); ++d) {
        if (!is_pres[static_cast<size_t>(d)]) {
            free_dofs.push_back(d);
        }
    }
    Eigen::MatrixXd Kff(free_dofs.size(), free_dofs.size());
    Eigen::VectorXd Ff = Eigen::VectorXd::Zero(free_dofs.size());
    for (size_t i = 0; i < free_dofs.size(); ++i) {
        Ff[i] = F[free_dofs[i]];
        for (size_t j = 0; j < free_dofs.size(); ++j) {
            Kff(i, j) = Km(free_dofs[i], free_dofs[j]);
        }
        for (int d = 0; d < merged.ndof(); ++d) {
            if (is_pres[static_cast<size_t>(d)]) {
                Ff[i] -= Km(free_dofs[i], d) * u_pres[d];
            }
        }
    }
    const Eigen::VectorXd u_free = Kff.ldlt().solve(Ff);
    Eigen::VectorXd u = u_pres;
    for (size_t i = 0; i < free_dofs.size(); ++i) {
        u[free_dofs[i]] = u_free[i];
    }
    ControlResult res;
    for (size_t n = 0; n < merged.pos.size(); ++n) {
        const Vec3 p = merged.pos[static_cast<size_t>(n)];
        const Vec3 ue = A * p;
        for (int c = 0; c < 3; ++c) {
            res.err[c] = std::max(
                res.err[c],
                std::abs(u[merged.dof(static_cast<int>(n), c)] - ue[c]));
        }
    }
    return res;
}

TEST(TiePatchTest, TensionControlMergedNoTie) {
    const double eps_z = 0.002;
    const double nu = 0.25;
    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    A(0, 0) = -nu * eps_z;
    A(1, 1) = -nu * eps_z;
    A(2, 2) = eps_z;
    const ControlResult r = run_merged_control(A);
    EXPECT_LT(r.err[0], 1e-9);
    EXPECT_LT(r.err[1], 1e-9);
    EXPECT_LT(r.err[2], 1e-9);
}

TEST(TiePatchTest, ShearControlMergedNoTie) {
    // The target u_x = gamma*z requires t_z = +/- G*gamma on x=1/0.
    // Omitting these loads gives max |u_z| = 5.294117647e-4; consistent
    // lateral tractions restore the affine field with production stiffness.
    const double gamma = 0.001;
    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    A(0, 2) = gamma;
    const ControlResult r = run_merged_control(A);
    EXPECT_LT(r.err[0], 1e-9) << "driving component must stay exact";
    EXPECT_LT(r.err[1], 1e-9) << "target affine field: u_y = 0";
    EXPECT_LT(r.err[2], 1e-9)
        << "target affine field: u_z = 0 with consistent lateral tractions";
}

TEST(TiePatchTest, ElementStressUniform) {
    const double eps_z = 0.002;
    const double nu = 0.25;
    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    A(0, 0) = -nu * eps_z;
    A(1, 1) = -nu * eps_z;
    A(2, 2) = eps_z;

    TwoBlockModel tb = build_two_block();
    const Eigen::MatrixXd Kd = assemble_dense(tb.model);
    const Eigen::SparseMatrix<double, Eigen::RowMajor> K = to_sparse(Kd);
    const Eigen::VectorXd F = Eigen::VectorXd::Zero(tb.model.ndof());
    const TieWeights w = tiemortar::assemble_tie_weights(
        tb.slave_facets, tb.slave_nodes, tb.master_facets, tb.master_nodes, 7);
    const std::vector<TieRow> rows = rows_from_weights(tb, w);
    std::vector<int> prescribed;
    Eigen::VectorXd pres_val;
    auto prescribe_node = [&](int n) {
        const Vec3 p = tb.model.pos[static_cast<size_t>(n)];
        const Vec3 ue = A * p;
        for (int c = 0; c < 3; ++c) {
            prescribed.push_back(tb.model.dof(n, c));
            pres_val.conservativeResize(pres_val.size() + 1);
            pres_val[pres_val.size() - 1] = ue[c];
        }
    };
    for (int n : tb.bottom_nodes) {
        prescribe_node(n);
    }
    for (int n = 17; n <= 25; ++n) {
        prescribe_node(n);
    }
    Eigen::VectorXd u;
    ASSERT_TRUE(tiemortar::solve_with_tie_elimination(
        K, F, rows, prescribed, pres_val, u));

    for (size_t n = 0; n < tb.model.nodes.size(); ++n) {
        tb.model.registry.emplace<Component::Displacement>(
            tb.model.nodes[n], u[tb.model.dof(static_cast<int>(n), 0)],
            u[tb.model.dof(static_cast<int>(n), 1)],
            u[tb.model.dof(static_cast<int>(n), 2)]);
    }
    const double E = 1000.0;
    const double sigma_zz = E * eps_z;
    for (size_t e = 0; e < tb.model.elements.size(); ++e) {
        Eigen::Vector<double, 6> stress, strain;
        ASSERT_TRUE(compute_c3d8r_stress_strain(
            tb.model.registry, tb.model.elements[e], tb.model.D, stress, strain));
        EXPECT_NEAR(stress[0], 0.0, 1e-8);
        EXPECT_NEAR(stress[1], 0.0, 1e-8);
        EXPECT_NEAR(stress[2], sigma_zz, 1e-8);
        EXPECT_NEAR(stress[3], 0.0, 1e-8);
        EXPECT_NEAR(stress[4], 0.0, 1e-8);
        EXPECT_NEAR(stress[5], 0.0, 1e-8);
    }
}

TEST(TiePatchTest, MatchedGridTiedMatchesMergedModel) {
    // Tied model: two hexa blocks with duplicated interface nodes.
    PatchModel tied;
    tied.D = isotropic_D(1000.0, 0.25);
    // Layers: k=0 z=0 (nodes 0..3), k=1 z=1 (4..7, lower interface),
    // k=2 z=1 (8..11, upper interface, coincident), k=3 z=2 (12..15).
    const double layer_z[4] = {0.0, 1.0, 1.0, 2.0};
    for (int k = 0; k < 4; ++k) {
        for (const Vec3& base :
             {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)}) {
            tied.add_node(base + Vec3(0, 0, layer_z[k]));
        }
    }
    tied.add_hexa({0, 1, 2, 3, 4, 5, 6, 7});
    tied.add_hexa({8, 9, 10, 11, 12, 13, 14, 15});

    const std::vector<Facet> slave_facets = {rect_facet(0, 0, 1, 1, 1.0)};
    const std::vector<std::array<int, 4>> slave_nodes = {{8, 9, 10, 11}};
    const std::vector<Facet> master_facets = {rect_facet(0, 0, 1, 1, 1.0)};
    const std::vector<std::array<int, 4>> master_nodes = {{4, 5, 6, 7}};
    const TieWeights w = tiemortar::assemble_tie_weights(
        slave_facets, slave_nodes, master_facets, master_nodes, 7);
    ASSERT_EQ(w.rows.size(), 4u);
    for (const auto& row : w.rows) {
        ASSERT_EQ(row.masters.size(), 1u);
        EXPECT_NEAR(row.weights[0], 1.0, 1e-12);
    }

    const Eigen::MatrixXd Kt = assemble_dense(tied);
    Eigen::VectorXd Ft = Eigen::VectorXd::Zero(tied.ndof());
    const double p = 0.4;
    for (int n = 12; n < 16; ++n) {
        Ft[tied.dof(n, 2)] = p / 4.0;
    }
    std::vector<TieRow> rows;
    for (const auto& row : w.rows) {
        for (int c = 0; c < 3; ++c) {
            TieRow r;
            r.slave = tied.dof(row.slave, c);
            r.masters.emplace_back(tied.dof(row.masters[0], c), row.weights[0]);
            rows.push_back(std::move(r));
        }
    }
    std::vector<int> prescribed;
    Eigen::VectorXd pres_val;
    for (int n = 0; n < 4; ++n) {
        for (int c = 0; c < 3; ++c) {
            prescribed.push_back(tied.dof(n, c));
            pres_val.conservativeResize(pres_val.size() + 1);
            pres_val[pres_val.size() - 1] = 0.0;
        }
    }
    Eigen::VectorXd u_tied;
    ASSERT_TRUE(tiemortar::solve_with_tie_elimination(
        to_sparse(Kt), Ft, rows, prescribed, pres_val, u_tied));

    // Merged model: single 2-hexa stack sharing interface nodes.
    PatchModel merged;
    merged.D = isotropic_D(1000.0, 0.25);
    for (int k = 0; k < 3; ++k) {
        for (const Vec3& base : {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)}) {
            merged.add_node(base + Vec3(0, 0, k));
        }
    }
    // nodes 0..3 z=0, 4..7 z=1, 8..11 z=2 (shared interface).
    merged.add_hexa({0, 1, 2, 3, 4, 5, 6, 7});
    merged.add_hexa({4, 5, 6, 7, 8, 9, 10, 11});
    const Eigen::MatrixXd Km = assemble_dense(merged);
    Eigen::VectorXd Fm = Eigen::VectorXd::Zero(merged.ndof());
    for (int n = 8; n < 12; ++n) {
        Fm[merged.dof(n, 2)] = p / 4.0;
    }
    std::vector<int> free_dofs;
    for (int d = 0; d < merged.ndof(); ++d) {
        if (d / 3 >= 4) {  // nodes 0..3 fixed
            free_dofs.push_back(d);
        }
    }
    Eigen::MatrixXd Kff(free_dofs.size(), free_dofs.size());
    Eigen::VectorXd Ff(free_dofs.size());
    for (size_t i = 0; i < free_dofs.size(); ++i) {
        for (size_t j = 0; j < free_dofs.size(); ++j) {
            Kff(i, j) = Km(free_dofs[i], free_dofs[j]);
        }
        Ff[i] = Fm[free_dofs[i]];
    }
    const Eigen::VectorXd u_free = Kff.ldlt().solve(Ff);
    Eigen::VectorXd u_merged = Eigen::VectorXd::Zero(merged.ndof());
    for (size_t i = 0; i < free_dofs.size(); ++i) {
        u_merged[free_dofs[i]] = u_free[i];
    }

    // Tied nodes 0..11 <-> merged 0..7,12..15 <-> merged 8..11; tied slaves
    // 8..11 coincide with merged 4..7.
    for (int n = 0; n <= 11; ++n) {
        const int merged_n = (n >= 8) ? n - 4 : n;
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(u_tied[tied.dof(n, c)], u_merged[merged.dof(merged_n, c)], 1e-10)
                << "tied node " << n << " comp " << c;
        }
    }
    for (int n = 12; n <= 15; ++n) {
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(u_tied[tied.dof(n, c)], u_merged[merged.dof(n - 4, c)], 1e-10)
                << "tied node " << n << " comp " << c;
        }
    }
}

// ===========================================================================
// Quadratic tie facets (T6 / Q8, C3D10 / C3D20 surfaces)
// ===========================================================================

namespace {

tiemortar::TieFacet quad8_facet(double x0, double y0, double x1, double y1,
                                double z) {
    tiemortar::TieFacet f;
    f.nnodes = 8;
    const double xm = 0.5 * (x0 + x1);
    const double ym = 0.5 * (y0 + y1);
    f.x[0] = Vec3(x0, y0, z);
    f.x[1] = Vec3(x1, y0, z);
    f.x[2] = Vec3(x1, y1, z);
    f.x[3] = Vec3(x0, y1, z);
    f.x[4] = Vec3(xm, y0, z);
    f.x[5] = Vec3(x1, ym, z);
    f.x[6] = Vec3(xm, y1, z);
    f.x[7] = Vec3(x0, ym, z);
    return f;
}

tiemortar::TieFacet tri6_facet(double x0, double y0, double h, double z) {
    tiemortar::TieFacet f;
    f.nnodes = 6;
    f.x[0] = Vec3(x0, y0, z);
    f.x[1] = Vec3(x0 + h, y0, z);
    f.x[2] = Vec3(x0, y0 + h, z);
    f.x[3] = Vec3(x0 + 0.5 * h, y0, z);
    f.x[4] = Vec3(x0 + 0.5 * h, y0 + 0.5 * h, z);
    f.x[5] = Vec3(x0, y0 + 0.5 * h, z);
    return f;
}

// Parent-domain coordinates of the T6/Q8 nodes (same ordering as the facets).
std::vector<Vec2> quad8_parent_nodes() {
    return {Vec2(-1, -1), Vec2(1, -1), Vec2(1, 1), Vec2(-1, 1),
            Vec2(0, -1), Vec2(1, 0), Vec2(0, 1), Vec2(-1, 0)};
}

std::vector<Vec2> tri6_parent_nodes() {
    return {Vec2(0, 0), Vec2(1, 0), Vec2(0, 1),
            Vec2(0.5, 0), Vec2(0.5, 0.5), Vec2(0, 0.5)};
}

}  // namespace

TEST(TieQuadFacet, ShapeFunctionsAreNodalAndPartitionUnity) {
    const auto q8 = quad8_facet(0, 0, 1, 1, 0);
    const auto t6 = tri6_facet(0, 0, 1, 0);
    for (const auto& [facet, parents] :
         std::vector<std::pair<tiemortar::TieFacet, std::vector<Vec2>>>{
             {q8, quad8_parent_nodes()}, {t6, tri6_parent_nodes()}}) {
        double N[8];
        for (int a = 0; a < facet.nnodes; ++a) {
            tiemortar::tie_facet_shape(facet, parents[static_cast<size_t>(a)], N);
            for (int b = 0; b < facet.nnodes; ++b) {
                EXPECT_NEAR(N[b], a == b ? 1.0 : 0.0, 1e-14)
                    << "nnodes " << facet.nnodes << " node " << a;
            }
        }
        // Interior samples: partition of unity.
        for (const Vec2& xi : {Vec2(0.1, 0.2), Vec2(-0.3, 0.4), Vec2(0.25, 0.25)}) {
            double sum = 0.0;
            tiemortar::tie_facet_shape(facet, xi, N);
            for (int b = 0; b < facet.nnodes; ++b) sum += N[b];
            EXPECT_NEAR(sum, 1.0, 1e-13) << "nnodes " << facet.nnodes;
        }
        // Gradient of the partition of unity vanishes.
        Vec2 dN[8];
        tiemortar::tie_facet_shape_grad(facet, Vec2(0.1, 0.2), dN);
        Vec2 gsum = Vec2::Zero();
        for (int b = 0; b < facet.nnodes; ++b) gsum += dN[b];
        EXPECT_NEAR(gsum.norm(), 0.0, 1e-13) << "nnodes " << facet.nnodes;
    }
}

TEST(TieQuadFacet, DiscreteDualBasisIsBiorthogonalForItsOwnRule) {
    for (const auto& facet : {quad8_facet(-1, 2, 3, 5, 1.5), tri6_facet(1, -2, 2, 0)}) {
        Eigen::Matrix<double, 8, 8> a;
        Eigen::Matrix<double, 8, 1> diag;
        ASSERT_TRUE(tiemortar::build_dual_basis(facet, a, &diag));
        std::vector<std::pair<Vec2, double>> samples;
        ASSERT_TRUE(tiemortar::quadratic_sample_points(facet, samples));
        Eigen::MatrixXd mass = Eigen::MatrixXd::Zero(facet.nnodes, facet.nnodes);
        for (const auto& s : samples) {
            double N[8];
            tiemortar::tie_facet_shape(facet, s.first, N);
            for (int c = 0; c < facet.nnodes; ++c) {
                for (int b = 0; b < facet.nnodes; ++b) {
                    mass(c, b) += s.second * N[c] * N[b];
                }
            }
        }
        // int N_hat_A N_B == delta_AB v_A with N_hat_A = sum_C a_AC N_C.
        for (int A = 0; A < facet.nnodes; ++A) {
            for (int B = 0; B < facet.nnodes; ++B) {
                double value = 0.0;
                for (int C = 0; C < facet.nnodes; ++C) {
                    value += a(A, C) * mass(C, B);
                }
                const double expected = (A == B) ? diag[A] : 0.0;
                EXPECT_NEAR(value, expected, 1e-12 * std::abs(diag[A]) + 1e-16)
                    << "nnodes " << facet.nnodes << " A " << A << " B " << B;
            }
        }
        // The Q8 corner node integral is negative; the T6 corner one is zero
        // and must fall back to the positive mass diagonal.
        EXPECT_GT(std::abs(diag[0]), 0.0);
    }
}

TEST(TieQuadWeights, ConformingQ8IsIdentityOnEveryNode) {
    const auto slave = quad8_facet(0, 0, 1, 1, 0);
    const auto master = quad8_facet(0, 0, 1, 1, 0);
    std::array<int, 8> slave_ids{};
    std::array<int, 8> master_ids{};
    for (int i = 0; i < 8; ++i) {
        slave_ids[static_cast<size_t>(i)] = i;
        master_ids[static_cast<size_t>(i)] = 8 + i;
    }
    const auto w = tiemortar::assemble_tie_weights({slave}, {slave_ids}, {master},
                                                   {master_ids}, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    EXPECT_TRUE(w.untied.empty());
    ASSERT_EQ(w.rows.size(), 8u);
    for (const auto& row : w.rows) {
        ASSERT_EQ(row.masters.size(), 1u) << "slave " << row.slave;
        EXPECT_EQ(row.masters[0], row.slave + 8);
        EXPECT_NEAR(row.weights[0], 1.0, 1e-12);
    }
}

TEST(TieQuadWeights, ConformingT6IsIdentityOnEveryNode) {
    const auto slave = tri6_facet(0, 0, 1, 0);
    const auto master = tri6_facet(0, 0, 1, 0);
    std::array<int, 8> slave_ids{};
    std::array<int, 8> master_ids{};
    for (int i = 0; i < 6; ++i) {
        slave_ids[static_cast<size_t>(i)] = i;
        master_ids[static_cast<size_t>(i)] = 6 + i;
    }
    const auto w = tiemortar::assemble_tie_weights({slave}, {slave_ids}, {master},
                                                   {master_ids}, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    EXPECT_TRUE(w.untied.empty());
    ASSERT_EQ(w.rows.size(), 6u);
    for (const auto& row : w.rows) {
        ASSERT_EQ(row.masters.size(), 1u) << "slave " << row.slave;
        EXPECT_EQ(row.masters[0], row.slave + 6);
        EXPECT_NEAR(row.weights[0], 1.0, 1e-12);
    }
}

TEST(TieQuadWeights, CoarseQ8SlaveAgainstRefinedMasterKeepsPartitionOfUnity) {
    // Slave: one Q8 facet over [0,1]^2. Master: 2x2 Q8 mesh with shared nodes
    // (2:1 refinement), non-matching interface.
    const auto slave = quad8_facet(0, 0, 1, 1, 0);
    std::array<int, 8> slave_ids{};
    for (int i = 0; i < 8; ++i) {
        slave_ids[static_cast<size_t>(i)] = i;
    }

    std::map<std::tuple<long long, long long>, int> interned;
    auto intern = [&](double x, double y) {
        const auto key = std::make_tuple(
            static_cast<long long>(std::llround(x * 1e9)),
            static_cast<long long>(std::llround(y * 1e9)));
        auto it = interned.find(key);
        if (it != interned.end()) {
            return it->second;
        }
        const int id = 100 + static_cast<int>(interned.size());
        interned.emplace(key, id);
        return id;
    };

    std::vector<tiemortar::TieFacet> master_facets;
    std::vector<std::array<int, 8>> master_nodes;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const double x0 = 0.5 * i;
            const double y0 = 0.5 * j;
            const auto f = quad8_facet(x0, y0, x0 + 0.5, y0 + 0.5, 0);
            std::array<int, 8> ids{};
            for (int a = 0; a < 8; ++a) {
                ids[static_cast<size_t>(a)] = intern(f.x[static_cast<size_t>(a)].x(),
                                                     f.x[static_cast<size_t>(a)].y());
            }
            master_facets.push_back(f);
            master_nodes.push_back(ids);
        }
    }

    const auto w = tiemortar::assemble_tie_weights({slave}, {slave_ids},
                                                   master_facets, master_nodes,
                                                   7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    EXPECT_TRUE(w.untied.empty());
    ASSERT_EQ(w.rows.size(), 8u);
    for (const auto& row : w.rows) {
        double sum = 0.0;
        for (double weight : row.weights) sum += weight;
        EXPECT_NEAR(sum, 1.0, 1e-12) << "slave " << row.slave;
        EXPECT_GT(row.masters.size(), 1u) << "slave " << row.slave;
    }
}

// Q8 slave sampling identified from the native S06 trace
// (abaqus-research/evidence/2026-11-24-s06-q8-tie): 9x9 tensor-product points
// at a/4 * {-4,...,4} per direction with a = 0.9151720125482872, interior
// weight 1 and end-point weight 0.8604001506614454, discrete dual basis from
// the same rule and node-integral normalization. The assembled weights must
// reproduce the measured 21x65 Abaqus mapping (reconstruction error 9.89e-15).
TEST(TieQuadWeights, Quad81MatchesIndependentlyMeasuredS06) {
    const auto nodes = s06q8fixture::nodes();
    const auto sf = s06q8fixture::slave_faces();
    const auto mf = s06q8fixture::master_faces();
    auto facets = [&](const auto& faces) {
        std::vector<tiemortar::TieFacet> result;
        for (const auto& conn : faces) {
            tiemortar::TieFacet f;
            f.nnodes = 8;
            for (int i = 0; i < 8; ++i) {
                f.x[static_cast<size_t>(i)] =
                    nodes.at(conn[static_cast<size_t>(i)]);
            }
            result.push_back(f);
        }
        return result;
    };
    const auto w = tiemortar::assemble_tie_weights(facets(sf), sf, facets(mf),
                                                   mf, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    EXPECT_TRUE(w.untied.empty());
    ASSERT_EQ(w.rows.size(), s06q8fixture::slave_ids.size());
    for (const auto& row : w.rows) {
        const auto si = std::find(s06q8fixture::slave_ids.begin(),
                                  s06q8fixture::slave_ids.end(), row.slave);
        ASSERT_NE(si, s06q8fixture::slave_ids.end());
        const auto index = static_cast<size_t>(si - s06q8fixture::slave_ids.begin());
        std::map<int, double> actual;
        for (size_t j = 0; j < row.masters.size(); ++j) {
            actual[row.masters[j]] = row.weights[j];
        }
        for (size_t j = 0; j < s06q8fixture::master_ids.size(); ++j) {
            EXPECT_NEAR(actual[s06q8fixture::master_ids[j]],
                        s06q8fixture::weights[index][j], 1e-12)
                << "slave=" << row.slave
                << " master=" << s06q8fixture::master_ids[j];
        }
    }
    // Sampling a shared master edge must not count it twice.
    auto reversed = mf;
    std::reverse(reversed.begin(), reversed.end());
    const auto reordered = tiemortar::assemble_tie_weights(
        facets(sf), sf, facets(reversed), reversed, 7, 0.0, true);
    ASSERT_TRUE(reordered.error.empty()) << reordered.error;
    ASSERT_EQ(reordered.rows.size(), w.rows.size());
    for (size_t i = 0; i < w.rows.size(); ++i) {
        EXPECT_EQ(reordered.rows[i].slave, w.rows[i].slave);
        EXPECT_EQ(reordered.rows[i].masters, w.rows[i].masters);
        ASSERT_EQ(reordered.rows[i].weights.size(), w.rows[i].weights.size());
        for (size_t j = 0; j < w.rows[i].weights.size(); ++j) {
            EXPECT_NEAR(reordered.rows[i].weights[j], w.rows[i].weights[j],
                        1e-12);
        }
    }
}

TEST(TieQuadWeights, QuadraticFacetRejectsTheOverlapBranch) {
    const auto slave = quad8_facet(0, 0, 1, 1, 0);
    std::array<int, 8> slave_ids{};
    std::array<int, 8> master_ids{};
    for (int i = 0; i < 8; ++i) {
        slave_ids[static_cast<size_t>(i)] = i;
        master_ids[static_cast<size_t>(i)] = 8 + i;
    }
    const auto w = tiemortar::assemble_tie_weights({slave}, {slave_ids}, {slave},
                                                   {master_ids}, 7, 0.0, false);
    EXPECT_FALSE(w.error.empty());
}

// T6 slave sampling identified from the native S48 trace
// (abaqus-research/evidence/2026-11-24-s48-t6-native): 45 points on the
// barycentric lattice a + h*(i,j,k), i+j+k = 8, with
// a = 0.03973296322692681, h = (1-3a)/8 and relative weights 1 (interior),
// 0.8392314238328508 (edge) and 0.7154010781638953 (corner), scaled so that
// the point weights sum to the facet area.
TEST(TieQuadFacet, T6RuleMatchesNativeLattice) {
    const auto facet = tri6_facet(0, 0, 1, 0);
    std::vector<std::pair<Vec2, double>> samples;
    ASSERT_TRUE(tiemortar::quadratic_sample_points(facet, samples));
    ASSERT_EQ(samples.size(), 45u);
    constexpr double a = 0.03973296322692681;
    int interior = 0;
    int edge = 0;
    int corner = 0;
    double weight_sum = 0.0;
    double first_moment = 0.0;
    double second_moment = 0.0;
    for (const auto& sample : samples) {
        const double L1 = 1.0 - sample.first.x() - sample.first.y();
        const int zeros = (std::abs(sample.first.x() - a) < 1e-12 ? 1 : 0) +
                          (std::abs(sample.first.y() - a) < 1e-12 ? 1 : 0) +
                          (std::abs(L1 - a) < 1e-12 ? 1 : 0);
        interior += (zeros == 0) ? 1 : 0;
        edge += (zeros == 1) ? 1 : 0;
        corner += (zeros == 2) ? 1 : 0;
        weight_sum += sample.second;
        first_moment += sample.second * L1;
        second_moment += sample.second * L1 * L1;
    }
    EXPECT_EQ(interior, 21);
    EXPECT_EQ(edge, 21);
    EXPECT_EQ(corner, 3);
    // tri6_facet(0,0,1,0) has area A = 1/2 and a constant |J| = 2A = 1.
    EXPECT_NEAR(weight_sum, 0.5, 1e-15);
    EXPECT_NEAR(first_moment, 0.5 / 3.0, 1e-15);
    // The identified weights preserve the second moment only to ~4e-11 of the
    // facet area; that measured residual is not tightened into the assertion.
    EXPECT_NEAR(second_moment, 0.5 / 6.0, 1e-10);
}

// The assembled T6 weights must reproduce the measured 81x25 S48 mapping
// (reconstruction error 1.11e-15, source abaqus-research/evidence/
// 2026-11-24-s48-t6-tie).
TEST(TieQuadWeights, T6_45MatchesIndependentlyMeasuredS48) {
    const auto nodes = s48t6fixture::nodes();
    const auto sf = s48t6fixture::slave_faces();
    const auto mf = s48t6fixture::master_faces();
    auto facets = [&](const auto& faces) {
        std::vector<tiemortar::TieFacet> result;
        for (const auto& conn : faces) {
            tiemortar::TieFacet f;
            f.nnodes = 6;
            for (int i = 0; i < 6; ++i) {
                f.x[static_cast<size_t>(i)] =
                    nodes.at(conn[static_cast<size_t>(i)]);
            }
            result.push_back(f);
        }
        return result;
    };
    const auto w = tiemortar::assemble_tie_weights(facets(sf), sf, facets(mf),
                                                   mf, 7, 0.0, true);
    ASSERT_TRUE(w.error.empty()) << w.error;
    EXPECT_TRUE(w.untied.empty());
    ASSERT_EQ(w.rows.size(), s48t6fixture::slave_ids.size());
    for (const auto& row : w.rows) {
        const auto si = std::find(s48t6fixture::slave_ids.begin(),
                                  s48t6fixture::slave_ids.end(), row.slave);
        ASSERT_NE(si, s48t6fixture::slave_ids.end());
        const auto index =
            static_cast<size_t>(si - s48t6fixture::slave_ids.begin());
        std::map<int, double> actual;
        for (size_t j = 0; j < row.masters.size(); ++j) {
            actual[row.masters[j]] = row.weights[j];
        }
        for (size_t j = 0; j < s48t6fixture::master_ids.size(); ++j) {
            EXPECT_NEAR(actual[s48t6fixture::master_ids[j]],
                        s48t6fixture::weights[index][j], 1e-12)
                << "slave=" << row.slave
                << " master=" << s48t6fixture::master_ids[j];
        }
    }
}
