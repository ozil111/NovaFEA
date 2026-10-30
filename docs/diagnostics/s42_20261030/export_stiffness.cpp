// Diagnostic exporter using the existing release library's C3D8R kernel.
// Input: research mesh.json. Output: dense symmetric K, doubles, sorted node IDs.
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <entt/entt.hpp>
#include <Eigen/Dense>
#include "components/mesh_components.h"
#include "element/c3d8r/C3D8RStiffnessMatrix.h"

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    nlohmann::json mesh;
    std::ifstream input(argv[1]); input >> mesh;
    std::map<int, entt::entity> nodes;
    entt::registry registry;
    for (auto it=mesh["nodes"].begin(); it!=mesh["nodes"].end(); ++it) {
        const auto e=registry.create(); const auto& x=it.value();
        registry.emplace<Component::Position>(e,x[0].get<double>(),x[1].get<double>(),x[2].get<double>());
        nodes.emplace(std::stoi(it.key()),e);
    }
    std::map<int,int> index;
    int count=0; for (const auto& [id,e]:nodes) index[id]=count++;
    Eigen::MatrixXd K=Eigen::MatrixXd::Zero(3*count,3*count);
    const double E=21000000., nu=.3;
    const double mu=E/(2*(1+nu)), lambda=E*nu/((1+nu)*(1-2*nu));
    Eigen::Matrix<double,6,6> D=Eigen::Matrix<double,6,6>::Zero();
    for (int i=0;i<3;++i) {
        for (int j=0;j<3;++j) D(i,j)=lambda+(i==j?2*mu:0.);
        D(3+i,3+i)=mu;
    }
    for (const auto& element:mesh["elements"]) {
        auto e=registry.create(); Component::Connectivity connectivity;
        auto ids=element.get<std::vector<int>>();
        for (int n:ids) connectivity.nodes.push_back(nodes.at(n));
        registry.emplace<Component::Connectivity>(e,std::move(connectivity));
        Eigen::MatrixXd Ke;
        compute_c3d8r_stiffness_matrix(registry,e,D,Ke);
        for (int a=0;a<8;++a) for (int b=0;b<8;++b)
            K.block<3,3>(3*index.at(ids[a]),3*index.at(ids[b]))+=Ke.block<3,3>(3*a,3*b);
    }
    std::ofstream output(argv[2],std::ios::binary);
    output.write(reinterpret_cast<const char*>(K.data()),K.size()*sizeof(double));
    return output.good()?0:3;
}
