#include "gtest/gtest.h"
#include "foreach_cell/ForeachCell.h"
#include "utils/misc/CellRandom.h"

using namespace dyablo;

// Emulate two partitions that assign different local IDs to the same blocks.
struct LogicalMesh
{
  uint32_t first_block = 0;
  KOKKOS_INLINE_FUNCTION
  Kokkos::Array<uint32_t, 3> get_logical_coords(LightOctree::OctantIndex oct) const
  {
    return {oct.iOct - first_block, 0, 0};
  }
  KOKKOS_INLINE_FUNCTION
  uint32_t getLevel(LightOctree::OctantIndex) const { return 4; }
};

void helper()
{
  constexpr int n = 128;
  Kokkos::View<uint64_t**> draws("draws", n, 3);
  Kokkos::View<double**> uniforms("uniforms", n, 3);
  Kokkos::View<double**> normals("normals", n, 3);
  Kokkos::View<int**> poisson("normals", n, 3);

  Kokkos::parallel_for("cell_random", n, KOKKOS_LAMBDA(int index) {
    // In increasing order
    ForeachCell::CellIndex cell({uint32_t(index / 8), false}, index % 8, 1, 2, 8, 4, 4);

    dyablo::rand::CellRandom rng1(0x16091992, cell, LogicalMesh{});

    draws(index, 0) = rng1.next_uint64();
    uniforms(index, 0) = rng1.drand();
    normals(index, 0) = rng1.normal();
    poisson(index, 0) = rng1.poisson(5.0);

    // In decreasing order [note: we need to reseed!]
    ForeachCell::CellIndex cell2({uint32_t((n - 1 - index) / 8), false}, (n - 1 - index) % 8, 1, 2, 8, 4, 4);

    dyablo::rand::CellRandom rng2(0x16091992, cell2, LogicalMesh{});

    draws(n - 1 - index, 1) = rng2.next_uint64();
    uniforms(n - 1 - index, 1) = rng2.drand();
    normals(n - 1 - index, 1) = rng2.normal();
    poisson(n - 1 - index, 1) = rng2.poisson(5.0);

    // A third draw, with a different hash
    dyablo::rand::CellRandom rng3(0x18021992, cell, LogicalMesh{});

    draws(index, 2) = rng3.next_uint64();
    uniforms(index, 2) = rng3.drand();
    normals(index, 2) = rng3.normal();
    poisson(index, 2) = rng3.poisson(5.0);
  });

  // Copy back to host
  auto draws_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, draws);
  auto uniforms_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, uniforms);
  auto normals_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, normals);
  auto poisson_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, poisson);

  for (int index = 0; index < n; ++index) {
    ForeachCell::CellIndex cell({uint32_t(index / 8), false}, index % 8, 1, 2, 8, 4, 4);
    dyablo::rand::CellRandom rng(0x16091992, cell, LogicalMesh{});

    // Device RNG should match host RNG called sequentially
    EXPECT_EQ(draws_h(index, 0), rng.next_uint64());
    EXPECT_EQ(uniforms_h(index, 0), rng.drand());
    EXPECT_NEAR(normals_h(index, 0), rng.normal(), 1e-12);   // Note: due to different handling of transcendantal functions, we can't test EXACT match here
    EXPECT_EQ(poisson_h(index, 0), rng.poisson(5.0));

    // Host arrays should match
    EXPECT_EQ(draws_h(index, 0), draws_h(index, 1));
    EXPECT_EQ(uniforms_h(index, 0), uniforms_h(index, 1));
    EXPECT_EQ(normals_h(index, 0), normals_h(index, 1));
    EXPECT_EQ(poisson_h(index, 0), poisson_h(index, 1));

    // Host arrays with different seeds should NOT match
    EXPECT_NE(draws_h(index, 0), draws_h(index, 2));
    EXPECT_NE(uniforms_h(index, 0), uniforms_h(index, 2));
    EXPECT_NE(normals_h(index, 0), normals_h(index, 2));
    // Note: we skip the following one because the Poisson distribution
    // can produce the same value even with different seeds
    // EXPECT_NE(poisson_h(index, 0), poisson_h(index, 2));
  }
}

TEST(CellRandom, ScheduleIndependent)
{
  // NVCC complains about `the enclosing parent function ("TestBody") for
  // an extended __host__ __device__ lambda cannot have private or protected access
  // within its class'
  helper();
}

TEST(CellRandom, CoordinatesAndDistributions)
{
  ForeachCell::CellIndex origin({0, false}, 0, 0, 0, 4, 4, 4);
  dyablo::rand::CellRandom rng(0, origin, LogicalMesh{});

  // Make sure we don't have hash collisions
  auto prev = rng.next_uint64();
  for (auto i = 0; i < 1000; ++i) {
    auto next = rng.next_uint64();
    EXPECT_NE(prev, next);
    prev = next;
  }

  // Make sure
  // - drand returns a value in (0, 1)
  // - normal returns a mean of 0 and variance of 1
  // - poisson returns a mean of lambda and variance of lambda
  double uniform_sum = 0;
  double normal_sum = 0, normal_square_sum = 0;
  double poisson_sum = 0, poisson_square_sum = 0;
  double poisson_large_sum = 0, poisson_large_square_sum = 0;
  constexpr int n = 1'000'000;
  constexpr double lam = 5.67;
  constexpr double lam_big = 218.1234;
  for (int i = 0; i < n; ++i) {
    const double u = rng.drand();
    ASSERT_GT(u, 0.0);
    ASSERT_LT(u, 1.0);
    uniform_sum += u;

    const double z = rng.normal();
    normal_sum += z;
    normal_square_sum += z * z;

    const int k = rng.poisson(lam);
    poisson_sum += k;
    poisson_square_sum += (k - lam) * (k - lam);

    const int k2 = rng.poisson(lam_big);
    poisson_large_sum += k2;
    poisson_large_square_sum += (k2 - lam_big) * (k2 - lam_big);
  }
  // Tolerance of 5 sigmas
  const double tol = 5 / std::sqrt(n);
  EXPECT_NEAR(uniform_sum / n, 0.5, tol);

  EXPECT_NEAR(normal_sum / n, 0.0, tol);
  EXPECT_NEAR(normal_square_sum / n, 1.0, tol);

  const double poisson_mean_tol = 5 * std::sqrt(lam / n);
  const double poisson_variance_tol = 5 * std::sqrt((lam + 2 * lam * lam) / n);
  EXPECT_NEAR(poisson_sum / n, lam, poisson_mean_tol);
  EXPECT_NEAR(poisson_square_sum / n, lam, poisson_variance_tol);

  const double poisson_large_mean_tol = 5 * std::sqrt(lam_big / n);
  const double poisson_large_variance_tol = 5 * std::sqrt((lam_big + 2 * lam_big * lam_big) / n);
  EXPECT_NEAR(poisson_large_sum / n, lam_big, poisson_large_mean_tol);
  EXPECT_NEAR(poisson_large_square_sum / n, lam_big, poisson_large_variance_tol);

}
