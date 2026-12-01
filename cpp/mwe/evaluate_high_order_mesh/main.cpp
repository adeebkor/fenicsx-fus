// ========================================================
// 
// ========================================================

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <ranges>
#include <vector>
#include <basix/finite-element.h>
#include <basix/quadrature.h>
#include <basix/mdspan.hpp>
#include <dolfinx.h>
#include <dolfinx/io/XDMFFile.h>

using namespace dolfinx;
using T = double;

int main(int argc, char* argv[])
{
    dolfinx::init_logging(argc, argv);
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    {
        // Map from quadrature points to basix quadrature degree
        std::map<int, int> qdegree;
        qdegree[2] = 3;
        qdegree[3] = 4;
        qdegree[4] = 5;
        qdegree[5] = 6;
        qdegree[6] = 8;
        qdegree[7] = 10;
        qdegree[8] = 12;
        qdegree[9] = 14;
        qdegree[10] = 16;

        // Read 3D mesh
        int geom_order = 2;
        auto coord_element = fem::CoordinateElement<T>(mesh::CellType::hexahedron, geom_order);
        io::XDMFFile fmesh(MPI_COMM_WORLD, "../mesh.xdmf", "r");
        auto mesh = std::make_shared<mesh::Mesh<T>>(
            fmesh.read_mesh(coord_element, mesh::GhostMode::none, "spherical_scatterer_penetrable_3d_1"));
        mesh->topology()->create_connectivity(2, 3);

        auto& geometry = mesh->geometry();
        const auto& cmap = geometry.cmaps().front();
        const auto x_dofmap = geometry.dofmaps().front();
        std::cout << "Geometry degree: " << cmap.degree() << '\n';
        std::cout << "Geometry nodes per cell: " << x_dofmap.extent(1) << '\n';
        
        // Create function space for the 3D mesh
        constexpr int degreeOfBasis = 4;
        basix::FiniteElement element = basix::create_element<T>(
            basix::element::family::P, basix::cell::type::hexahedron, degreeOfBasis,
            basix::element::lagrange_variant::gll_warped,
            basix::element::dpc_variant::unset, false
        );

        std::shared_ptr<fem::FunctionSpace<T>> V 
            = std::make_shared<fem::FunctionSpace<T>>(fem::create_functionspace<T>(mesh, std::make_shared<fem::FiniteElement<T>>(element)));

        // Create 3D function
        std::shared_ptr<fem::Function<T>> u = std::make_shared<fem::Function<T>>(V);

        // Interpolate 3D function
        u->interpolate(
            [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
            {
                std::vector<T> u;
                for (std::size_t p = 0; p < x.extent(1); ++p)
                {
                    u.push_back(10.0 * std::sin(2.0 * M_PI * x(0, p)));
                }
            
            return {u, {u.size()}};
            }
        );
        u->x()->scatter_fwd();

        // --------------------------------------------------------------------
        // Evaluate on a surface
        const std::size_t num_points = 100;

        // Create evaluation point coordinates
        std::vector<T> point_coordinates(3*num_points*num_points);
        for (std::size_t i = 0; i < num_points; i++) {
            for (std::size_t j = 0; j < num_points; j++) {
                point_coordinates[3*j + 3*i*num_points] = -1.0 + 2.0*j/(num_points-1);
                point_coordinates[3*j + 3*i*num_points + 1] = -1.0 + 2.0*i/(num_points-1);
                point_coordinates[3*j + 3*i*num_points + 2] = 0.0;
            }
        }

        const int tdim = mesh->topology()->dim();
        mesh->topology()->create_entities(tdim);
        auto map = mesh->topology()->index_map(tdim);
        const std::int32_t num_entities = map->size_local() + map->num_ghosts();
        std::vector<std::int32_t> entities(num_entities);
        std::iota(entities.begin(), entities.end(), 0);

        // Compute evaluation parameters
        auto bb_tree = geometry::BoundingBoxTree<T>(*mesh, tdim, 1e-6, entities);
        auto cell_candidates = compute_collisions<T>(bb_tree, point_coordinates);
        auto colliding_cells = geometry::compute_colliding_cells<T>(
            *mesh, cell_candidates, point_coordinates);
        
        std::vector<std::int32_t> cells;
        std::vector<T> points_on_proc;

        for (std::size_t i = 0; i < num_points*num_points; ++i) {
            for (std::int32_t cell : colliding_cells.links(i)) {
                std::cout << i << " possible cell: " << cell << " ";
            }
            std::cout << "\n";
        }

        /*
        for (std::size_t i = 0; i < num_points*num_points; ++i) {
            auto link = colliding_cells.links(i);
            if (link.size() > 0) {
                points_on_proc.push_back(point_coordinates[3*i]);
                points_on_proc.push_back(point_coordinates[3*i + 1]);
                points_on_proc.push_back(point_coordinates[3*i + 2]);
                cells.push_back(link[0]);
            }
        }

        std::size_t num_points_local = points_on_proc.size() / 3;

        // Evaluate function
        std::vector<T> u_eval(num_points_local);
        u->eval(points_on_proc, {num_points_local, 3}, cells, u_eval,
                {num_points_local, 1}, 1e-5, 500);

        // Print to file
        T * u_value = u_eval.data();
        T * p_value = points_on_proc.data();

        int mpi_rank, mpi_size;
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

        for (int i = 0; i < mpi_size; ++i) {
            if (mpi_rank == i) {
                std::ofstream MyFile("surface_data.txt", std::ios_base::app);
                for (std::size_t i = 0; i < num_points_local; ++i) {
                    MyFile << *(p_value + 3*i) << "," 
                           << *(p_value + 3*i + 1) << "," 
                           << *(u_value + i) << std::endl;
                }
                MyFile.close();
            }
            MPI_Barrier(MPI_COMM_WORLD);
        }
    */
    }
    PetscFinalize();
    
    return 0;
}