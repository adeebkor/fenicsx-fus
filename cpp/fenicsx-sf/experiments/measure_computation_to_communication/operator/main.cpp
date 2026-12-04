//
// The code collects data for determining the computation to communication ratio
// =============================================================================
// Copyright (C) 2026 Adeeb Arif Kor

#include "forms.h"
#include "spectral_op.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <dolfinx.h>
#include <dolfinx/fem/Constant.h>
#include <dolfinx/io/XDMFFile.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <set>
#include <string>
#include <vector>

using T = double;

using namespace dolfinx;

template <typename T>
const T compute_diffusivity_of_sound(const T w0, const T c0, const T alpha) {
  const T diffusivity = 2 * alpha * c0 * c0 * c0 / w0 / w0;

  return diffusivity;
}

int main(int argc, char* argv[]) {
    dolfinx::init_logging(argc, argv);
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    {
        // MPI
        int mpi_rank, mpi_size;
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

        // Material parameters (Water)
        const T speedOfSoundWater = 1500.0; // (m/s)
        const T densityWater = 1000.0;      // (kg/m^3)

        // Set polynomial degree
        const int P = 8;

        // Set number of elements (large)
        // std::size_t N;
        // if (P == 2) {
        // N = 168;
        // }
        // if (P == 3) {
        // N = 112;
        // }
        // if (P == 4) {
        // N = 84;
        // }
        // if (P == 5) {
        // N = 68;
        // }
        // if (P == 6) {
        // N = 56;
        // }

        // Set number of elements (small)
        std::int64_t N;
        if (P == 2) {
        N = 8;
        }
        if (P == 3) {
        N = 85;
        }
        if (P == 4) {
        N = 64;
        }
        if (P == 5) {
        N = 51;
        }
        if (P == 6) {
        N = 43;
        }
        if (P == 7) {
        N = 37;
        }
        if (P == 8) {
        N = 32;
        }

        // Create mesh
        auto part = mesh::create_cell_partitioner(mesh::GhostMode::none);
        auto mesh = std::make_shared<mesh::Mesh<T>>(mesh::create_box<T>(MPI_COMM_WORLD, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {N, N, N},
                            mesh::CellType::hexahedron, part));
        
        auto element = basix::create_element<T>(
        basix::element::family::P, basix::cell::type::hexahedron, P,
        basix::element::lagrange_variant::gll_warped,
        basix::element::dpc_variant::unset, false);

        auto V = std::make_shared<fem::FunctionSpace<T>>(
            fem::create_functionspace(mesh, element, {}));

        auto ndofs = V->dofmap()->index_map->size_global();

        if (mpi_rank == 0)
            std::cout << "Number of global DOFs: " << ndofs << "\n";

        // Compute dofs for each dof types
        const auto owned_dofs = V->dofmap()->index_map->size_local();
        const auto ghost_dofs = V->dofmap()->index_map->num_ghosts();
        const auto shared_dofs = V->dofmap()->index_map->shared_indices().size();
        const auto interior_dofs = owned_dofs - shared_dofs;
        
        std::cout << "Rank " << mpi_rank << " owns " << owned_dofs << " DOFs.\n";
        std::cout << "Rank " << mpi_rank << " stores " << ghost_dofs << " ghost DOFs.\n";
        std::cout << "Rank " << mpi_rank << " has " << shared_dofs << " shared DOFs.\n";
        std::cout << "Rank " << mpi_rank << " has " << interior_dofs << " interior DOFs.\n";

        // Count bytes sent and received during communication
        const auto destinations = V->dofmap()->index_map->index_to_dest_ranks();

        std::size_t sent_values = 0;

        for (std::int32_t i = 0; i < owned_dofs; ++i) {
            sent_values += destinations.links(i).size();
        }
        std::cout << "Rank " << mpi_rank << " sends " << sent_values << " values to other ranks.\n";

        const std::size_t sent_bytes = sizeof(T) * sent_values;
        const std::size_t received_bytes = sizeof(T) * ghost_dofs;
        const std::size_t exchanged_bytes = sent_bytes + received_bytes;
        std::cout << "Rank " << mpi_rank << " sends " << sent_bytes << " bytes to other ranks.\n";
        std::cout << "Rank " << mpi_rank << " receives " << received_bytes << " bytes from other ranks.\n";
        std::cout << "Rank " << mpi_rank << " exchanges " << exchanged_bytes << " payload bytes per forward exchange per vector.\n";

        // Use explicit types matching MPI_INT32_T
        const std::int32_t local_send = static_cast<std::int32_t>(sent_values);
        const std::int32_t local_ghost = static_cast<std::int32_t>(ghost_dofs);

        std::int32_t global_send = 0;
        std::int32_t global_ghost = 0;

        MPI_Allreduce(&local_send, &global_send, 1, MPI_INT32_T, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&local_ghost, &global_ghost, 1, MPI_INT32_T, MPI_SUM, MPI_COMM_WORLD);

        if (mpi_rank == 0) {
            std::cout << "Total sent values: " << global_send << "\n";
            std::cout << "Total ghost values: " << global_ghost << "\n";
            std::cout << "Send/receive count check: " << (global_send == global_ghost ? "PASSED" : "FAILED") << "\n";
        }

        // Count send and receive neighbors
        std::set<int> send_neighbors, receive_neighbors;

        for (std::int32_t i = 0; i < owned_dofs; ++i) {
            for (const auto& dest_rank : destinations.links(i)) {
                send_neighbors.insert(dest_rank);
            }
        }

        for (const int rank : V->dofmap()->index_map->owners()) {
            receive_neighbors.insert(rank);
        }

        std::cout << "Rank " << mpi_rank
                  << " has " << send_neighbors.size() << " send neighbors and "
                  << receive_neighbors.size() << " receive neighbors.\n";
    
        // Count local cells
        const int tdim = mesh->topology()->dim();
        const auto cell_map = mesh->topology()->index_map(tdim);

        const auto owned_cells = cell_map->size_local();  // Number of owned cells

        std::cout << "Rank " << mpi_rank << " owns " << owned_cells << " cells.\n";

        int total_cells = 0;

        MPI_Allreduce(&owned_cells, &total_cells, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        if (mpi_rank == 0)
            std::cout << "Total cells: " << total_cells << "\n";

        // Create a vector to hold the input function
        auto u = std::make_shared<fem::Function<T>>(V);
        u->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
        std::vector<T> u(x.extent(1));

        for (std::size_t p = 0; p < x.extent(1); ++p)
            u[p] = std::sin(x(0, p)) * std::cos(std::numbers::pi * x(1, p));

        return {u, {u.size()}};
        });
    
        // Create DG functions
        basix::FiniteElement element_DG = basix::create_element<T>(
        basix::element::family::P, basix::cell::type::hexahedron, 0,
        basix::element::lagrange_variant::gll_warped,
        basix::element::dpc_variant::unset, true
        );
        auto V_DG = std::make_shared<fem::FunctionSpace<T>>(
            fem::create_functionspace(mesh, element_DG));

        // Define cell functions
        auto c0 = std::make_shared<fem::Function<T>>(V_DG);
        auto rho0 = std::make_shared<fem::Function<T>>(V_DG);

        std::span<T> c0_ = c0->x()->mutable_array();
        std::span<T> rho0_ = rho0->x()->mutable_array();

        std::fill(c0_.begin(), c0_.end(), speedOfSoundWater);
        std::fill(rho0_.begin(), rho0_.end(), densityWater);

        // ------------------------------------------------------------------------
        // Setup stiffness operation
        std::vector<T> s_coeffs(c0_.size());
        for (std::size_t i = 0; i < s_coeffs.size(); ++i)
        s_coeffs[i] = -1.0 / rho0_[i];

        StiffnessSpectral3D<T, P> stiffness_spectral(V);
        auto stiff = std::make_shared<fem::Function<T>>(V);
        auto stiff_array = stiff->x()->mutable_array();

        // Sequence of operations to measure computation to communication ratio
        if (mpi_rank == 0) 
            std::cout << "MPI timer resolution: " << MPI_Wtick() << " seconds\n";

        // Warm-up run to ensure fair timing
        for (int i = 0; i < 5; ++i) {
            u->x()->scatter_fwd();
            std::fill(stiff_array.begin(), stiff_array.end(), 0.0);
            stiffness_spectral(*u->x(), s_coeffs, *stiff->x());
            stiff->x()->scatter_rev(std::plus<T>());
        }

        // Measurement: time each operation and accumulate durations
        double start_forward, forward_time;
        double start_prep, preparation_time;
        double start_comp, computation_time;
        double start_rev, reverse_time;
        double forward_total = 0.0, preparation_total = 0.0, computation_total = 0.0, reverse_total = 0.0;
        
        const int num_iterations = 50; // Number of iterations for averaging
        for (int i = 0; i < num_iterations; ++i) {
            // Update input ghost values -> forward communication
            start_forward = MPI_Wtime();
            u->x()->scatter_fwd();
            forward_time = MPI_Wtime() - start_forward;

            // Zero the output vector -> local preparation
            start_prep = MPI_Wtime();
            std::fill(stiff_array.begin(), stiff_array.end(), 0.0);
            preparation_time = MPI_Wtime() - start_prep;

            // Apply the local stiffness kernel -> computation
            start_comp = MPI_Wtime();
            stiffness_spectral(*u->x(), s_coeffs, *stiff->x());
            computation_time = MPI_Wtime() - start_comp;

            // Accumulate ghost contributions -> reverse communication
            start_rev = MPI_Wtime();
            stiff->x()->scatter_rev(std::plus<T>());
            reverse_time = MPI_Wtime() - start_rev;

            forward_total += forward_time;
            preparation_total += preparation_time;
            computation_total += computation_time;
            reverse_total += reverse_time;
        }

        // Average timings
        forward_time = forward_total / num_iterations;
        preparation_time = preparation_total / num_iterations;
        computation_time = computation_total / num_iterations;
        reverse_time = reverse_total / num_iterations;

        std::cout << std::scientific << std::setprecision(9);
        std::cout << "Rank " << mpi_rank
                  << ": forward=" << forward_time
                  << ", preparation=" << preparation_time
                  << ", computation=" << computation_time
                  << ", reverse=" << reverse_time
                  << " seconds\n";
        
        std::cout << "Rank " << mpi_rank
                  << ": owned_cells=" << owned_cells
                  << ", owned_dofs=" << owned_dofs
                  << ", sent_values=" << sent_values
                  << ", ghost_dofs=" << ghost_dofs
                  << '\n';

        // Pass the output filename as the first command-line argument
        const std::string output_filename = argc > 1 ? argv[1] : "results.csv";

        // Integer statistics for this rank
        const std::array<std::int64_t, 11> local_stats = {
            P, // Polynomial degree
            N, // Number of elements in each direction
            mpi_size, // Total number of MPI ranks
            mpi_rank, // Current MPI rank
            owned_cells, // Number of owned cells
            owned_dofs, // Number of owned DOFs
            static_cast<std::int64_t>(shared_dofs), // Number of shared DOFs
            static_cast<std::int64_t>(interior_dofs), // Number of interior DO
            ghost_dofs, // Number of ghost DOFs
            static_cast<std::int64_t>(sent_values), // Number of values sent to other ranks
            static_cast<std::int64_t>(send_neighbors.size()) // Number of send neighbors
        };

        // Include receive neighbors in the statistics
        const std::int64_t local_receive_neighbors = static_cast<std::int64_t>(receive_neighbors.size());

        const std::array<double, 4> local_times = {
            forward_time,
            preparation_time,
            computation_time,
            reverse_time
        };

        std::vector<std::int64_t> all_counts;
        std::vector<std::int64_t> all_receive_neighbors;
        std::vector<double> all_times;

        if (mpi_rank == 0) {
            all_counts.resize(mpi_size * local_stats.size());
            all_receive_neighbors.resize(mpi_size);
            all_times.resize(mpi_size * local_times.size());
        }

        MPI_Gather(
            local_stats.data(), local_stats.size(), MPI_INT64_T,
            all_counts.data(), local_stats.size(), MPI_INT64_T,
            0, MPI_COMM_WORLD);

        MPI_Gather(
            &local_receive_neighbors, 1, MPI_INT64_T,
            all_receive_neighbors.data(), 1, MPI_INT64_T,
            0, MPI_COMM_WORLD);

        MPI_Gather(
            local_times.data(), local_times.size(), MPI_DOUBLE,
            all_times.data(), local_times.size(), MPI_DOUBLE,
            0, MPI_COMM_WORLD);

        if (mpi_rank == 0) {
            std::ofstream csv(output_filename);

            if (!csv) {
                std::cerr << "Cannot open " << output_filename << " for writing.\n";
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            csv << "degree,cells_per_direction,mpi_size,rank,"
                << "owned_cells,owned_dofs,shared_dofs,interior_dofs,"
                << "ghost_dofs,sent_values,send_neighbors,receive_neighbors,"
                << "forward_time,preparation_time,computation_time,reverse_time\n";
            
            csv << std::scientific << std::setprecision(17);

            for (int rank = 0; rank < mpi_size; ++rank) {
                const auto count_offset = rank * local_stats.size();
                const auto time_offset = rank * local_times.size();

                for (std::size_t j = 0; j < local_stats.size(); ++j) {
                    csv << all_counts[count_offset + j] << ",";
                }

                csv << all_receive_neighbors[rank];

                for (std::size_t j = 0; j < local_times.size(); ++j) {
                    csv << "," << all_times[time_offset + j];
                }

                csv << "\n";
            }
        }
    }
    PetscFinalize();
}