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

// NVCC extended lambdas must be enclosed by a publicly accessible function.
void check_schedule_independent()
{
  constexpr int n = 128;
  Kokkos::View<uint64_t*> draws("draws", n * 6);
  Kokkos::View<double*> uniforms("uniforms", n * 2);
  Kokkos::View<double*> normals("normals", n * 2);
  Kokkos::parallel_for("cell_random", n, KOKKOS_LAMBDA(int index) {
    // Two passes visit cells in opposite orders.
    for (int pass = 0; pass < 2; ++pass) {
      int c = pass == 0 ? index : n - 1 - index;
      ForeachCell::CellIndex cell({uint32_t(c / 8), false}, c % 8, 1, 2, 8, 4, 4);
      dyablo::rand::CellRandom rng(42, cell, LogicalMesh{}, 100);
      draws(c * 4 + pass * 2) = rng.next_uint64();
      draws(c * 4 + pass * 2 + 1) = rng.next_uint64();
      uniforms(c * 2 + pass) = rng.drand();
      normals(c * 2 + pass) = rng.normal();
      ForeachCell::CellIndex renumbered({uint32_t(c / 8 + 1), false}, c % 8, 1, 2, 8, 4, 4);
      // Local block 1 now refers to global block 0.
      LogicalMesh shifted{1};
      dyablo::rand::CellRandom partitioned(42, renumbered, shifted, 100);
      draws(n * 4 + c * 2 + pass) = partitioned.next_uint64();
    }
  });
  auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, draws);
  auto uniform_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, uniforms);
  auto normal_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, normals);
  EXPECT_EQ(host(0), 0x72b9c6c3f7b12711ULL);
  EXPECT_EQ(host(1), 0x3984e7170c630a27ULL);
  for (int c = 0; c < n; ++c) {
    ForeachCell::CellIndex cell({uint32_t(c / 8), false}, c % 8, 1, 2, 8, 4, 4);
    dyablo::rand::CellRandom rng(42, cell, LogicalMesh{}, 100);
    EXPECT_EQ(host(c * 4), rng.next_uint64());
    EXPECT_EQ(host(c * 4), host(n * 4 + c * 2));
    EXPECT_EQ(host(c * 4), host(n * 4 + c * 2 + 1));
    EXPECT_EQ(host(c * 4 + 1), rng.next_uint64());
    EXPECT_EQ(uniform_host(c * 2), rng.drand());
    EXPECT_EQ(uniform_host(c * 2), uniform_host(c * 2 + 1));
    EXPECT_NEAR(normal_host(c * 2), rng.normal(), 1e-12);
    EXPECT_EQ(normal_host(c * 2), normal_host(c * 2 + 1));
    EXPECT_EQ(host(c * 4), host(c * 4 + 2));
    EXPECT_EQ(host(c * 4 + 1), host(c * 4 + 3));
    EXPECT_NE(host(c * 4), host(c * 4 + 1));
    EXPECT_GT(rng.drand(), 0.0);
    EXPECT_LT(rng.drand(), 1.0);
    dyablo::rand::CellRandom other_step(43, cell, LogicalMesh{}, 100), other_stream(42, cell, LogicalMesh{}, 101);
    EXPECT_NE(host(c * 4), other_step.next_uint64());
    EXPECT_NE(host(c * 4), other_stream.next_uint64());
    if (c) {
      EXPECT_NE(host(c * 4), host((c - 1) * 4));
    }
  }
}

TEST(CellRandom, ScheduleIndependent)
{
  check_schedule_independent();
}

TEST(CellRandom, CoordinatesAndDistributions)
{
  ForeachCell::CellIndex origin({0, false}, 0, 0, 0, 4, 4, 4);
  dyablo::rand::CellRandom baseline(0, origin, LogicalMesh{});
  const auto first = baseline.next_uint64();
  for (int axis = 0; axis < 4; ++axis) {
    dyablo::rand::CellRandom rng(0, axis == 0, axis == 1, axis == 2,
                               axis == 3 ? 5 : 4);
    EXPECT_NE(first, rng.next_uint64());
  }
  dyablo::rand::CellRandom rng(7, origin, LogicalMesh{});
  double uniform_sum = 0, normal_sum = 0, normal_square_sum = 0;
  constexpr int n = 100000;
  for (int i = 0; i < n; ++i) {
    const double u = rng.drand();
    ASSERT_GT(u, 0.0);
    ASSERT_LT(u, 1.0);
    uniform_sum += u;
    const double z = rng.normal();
    normal_sum += z;
    normal_square_sum += z * z;
  }
  EXPECT_NEAR(uniform_sum / n, 0.5, 0.005);
  EXPECT_NEAR(normal_sum / n, 0.0, 0.02);
  EXPECT_NEAR(normal_square_sum / n, 1.0, 0.03);
}
