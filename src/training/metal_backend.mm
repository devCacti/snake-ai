#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "metal_backend.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace snake::training::metal {
namespace {

constexpr std::size_t kMaximumCells = 40U * 40U;
constexpr std::uint64_t kRandomIncrement = 0x9e3779b97f4a7c15ULL;

struct MetalGameState {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t snakeLength = 0;
  std::uint32_t direction = 0;
  std::uint32_t score = 0;
  std::uint32_t steps = 0;
  std::uint32_t stepsSinceFood = 0;
  std::uint32_t status = 0;
  std::uint32_t starvationLimit = 0;
  std::uint32_t reachableFreeCount = 0;
  std::uint64_t rngState = 0;
  std::int32_t food = -1;
  std::int32_t endReason = 0;
};

struct MetalStepResult {
  std::uint32_t event = 0;
  std::uint32_t ateFood = 0;
  std::uint32_t done = 0;
};

static_assert(sizeof(MetalGameState) == 56);
static_assert(offsetof(MetalGameState, rngState) == 40);
static_assert(sizeof(MetalStepResult) == 12);

void ConsumeInitialFoodRandom(std::uint64_t& state, std::size_t bound) {
  const std::uint64_t unsignedBound = static_cast<std::uint64_t>(bound);
  const std::uint64_t threshold = (0U - unsignedBound) % unsignedBound;
  std::uint64_t value = 0;
  do {
    value = (state += kRandomIncrement);
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    value ^= value >> 31U;
  } while (value < threshold);
}

constexpr const char* kValidationKernel = R"metal(
#include <metal_stdlib>
using namespace metal;

constant uint kMaximumCells = 1600;
constant uint kRunning = 0;
constant uint kWon = 1;
constant uint kLost = 2;
constant uint kNone = 0;
constant uint kMoved = 1;
constant uint kAteFood = 2;
constant uint kHitWall = 3;
constant uint kHitObstacle = 4;
constant uint kHitSnake = 5;
constant uint kStarved = 6;
constant uint kWonEvent = 7;
constant uint kAlreadyFinished = 8;
constant uint kTrapped = 9;
constant ulong kRandomIncrement = 0x9e3779b97f4a7c15ul;

struct GameState {
  uint width;
  uint height;
  uint snakeLength;
  uint direction;
  uint score;
  uint steps;
  uint stepsSinceFood;
  uint status;
  uint starvationLimit;
  uint reachableFreeCount;
  ulong rngState;
  int food;
  int endReason;
};

struct StepResult {
  uint event;
  uint ateFood;
  uint done;
};

inline ulong next_random(device GameState& state) {
  ulong value = (state.rngState += kRandomIncrement);
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ul;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebul;
  return value ^ (value >> 31);
}

inline uint random_index(device GameState& state, uint upper_bound) {
  ulong bound = ulong(upper_bound);
  ulong threshold = (0ul - bound) % bound;
  ulong value = next_random(state);
  while (value < threshold) {
    value = next_random(state);
  }
  return uint(value % bound);
}

inline uint turned_direction(uint direction, uint action) {
  if (action == 0) {
    return (direction + 3) % 4;
  }
  if (action == 2) {
    return (direction + 1) % 4;
  }
  return direction;
}

inline int direction_x(uint direction) {
  return direction == 1 ? 1 : (direction == 3 ? -1 : 0);
}

inline int direction_y(uint direction) {
  return direction == 2 ? 1 : (direction == 0 ? -1 : 0);
}

inline void build_occupancy(device const GameState& state,
                            device const uint* body,
                            device const uchar* obstacles,
                            device uchar* occupied) {
  uint count = state.width * state.height;
  for (uint index = 0; index < count; ++index) {
    occupied[index] = 0;
  }
  for (uint segment = 0; segment < state.snakeLength; ++segment) {
    occupied[body[segment]] = 1;
  }
}

inline bool action_is_safe(device const GameState& state,
                           device const uint* body,
                           device const uchar* obstacles,
                           device const uchar* occupied,
                           uint action) {
  uint direction = turned_direction(state.direction, action);
  uint head = body[0];
  int x = int(head % state.width) + direction_x(direction);
  int y = int(head / state.width) + direction_y(direction);
  if (x < 0 || y < 0 || x >= int(state.width) || y >= int(state.height)) {
    return false;
  }
  uint destination = uint(y) * state.width + uint(x);
  bool growing = int(destination) == state.food;
  if (obstacles[destination] != 0) {
    return false;
  }
  if (occupied[destination] == 0) {
    return true;
  }
  return !growing && destination == body[state.snakeLength - 1];
}

inline void write_safe_actions(device const GameState& state,
                               device const uint* body,
                               device const uchar* obstacles,
                               device uchar* occupied,
                               device uchar* masks) {
  build_occupancy(state, body, obstacles, occupied);
  for (uint action = 0; action < 3; ++action) {
    masks[action] = state.status == kRunning &&
                            action_is_safe(state, body, obstacles, occupied, action)
                        ? 1
                        : 0;
  }
}

inline uint collect_reachable(device const GameState& state,
                              device const uint* body,
                              device const uchar* obstacles,
                              device const uchar* occupied,
                              device uint* queue,
                              device uint* free_cells,
                              device uint* visited) {
  uint cell_count = state.width * state.height;
  for (uint index = 0; index < cell_count; ++index) {
    visited[index] = 0;
  }
  uint head = body[0];
  uint queue_count = 1;
  queue[0] = head;
  visited[head] = 1;
  uint free_count = 0;
  for (uint cursor = 0; cursor < queue_count; ++cursor) {
    uint current = queue[cursor];
    if (occupied[current] == 0 && obstacles[current] == 0) {
      free_cells[free_count++] = current;
    }

    uint x = current % state.width;
    if (current >= state.width) {
      uint neighbor = current - state.width;
      if (visited[neighbor] == 0 && obstacles[neighbor] == 0 &&
          occupied[neighbor] == 0) {
        visited[neighbor] = 1;
        queue[queue_count++] = neighbor;
      }
    }
    if (x + 1 < state.width) {
      uint neighbor = current + 1;
      if (visited[neighbor] == 0 && obstacles[neighbor] == 0 &&
          occupied[neighbor] == 0) {
        visited[neighbor] = 1;
        queue[queue_count++] = neighbor;
      }
    }
    if (current + state.width < cell_count) {
      uint neighbor = current + state.width;
      if (visited[neighbor] == 0 && obstacles[neighbor] == 0 &&
          occupied[neighbor] == 0) {
        visited[neighbor] = 1;
        queue[queue_count++] = neighbor;
      }
    }
    if (x > 0) {
      uint neighbor = current - 1;
      if (visited[neighbor] == 0 && obstacles[neighbor] == 0 &&
          occupied[neighbor] == 0) {
        visited[neighbor] = 1;
        queue[queue_count++] = neighbor;
      }
    }
  }
  return free_count;
}

kernel void safe_actions(
    device const GameState* state [[buffer(0)]],
    device const uint* body [[buffer(1)]],
    device const uchar* obstacles [[buffer(2)]],
    device uchar* occupied [[buffer(3)]],
    device uchar* masks [[buffer(4)]],
    constant uint& environment_count [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
  if (index >= environment_count) {
    return;
  }
  device const GameState& game = state[index];
  uint offset = index * kMaximumCells;
  write_safe_actions(game, body + offset, obstacles + offset,
                     occupied + offset, masks + index * 3);
}

kernel void step_game(
    device GameState* state_buffer [[buffer(0)]],
    device uint* body [[buffer(1)]],
    device const uchar* obstacles [[buffer(2)]],
    device uchar* occupied [[buffer(3)]],
    device uint* queue [[buffer(4)]],
    device uint* free_cells [[buffer(5)]],
    device uint* visited [[buffer(6)]],
    device uchar* masks [[buffer(7)]],
    device StepResult* result [[buffer(8)]],
    device const uint* actions [[buffer(9)]],
    constant uint& environment_count [[buffer(10)]],
    constant uint& action_offset [[buffer(11)]],
    constant uint& result_offset [[buffer(12)]],
    uint index [[thread_position_in_grid]]) {
  if (index >= environment_count) {
    return;
  }
  device GameState& state = state_buffer[index];
  uint offset = index * kMaximumCells;
  device uint* game_body = body + offset;
  device const uchar* game_obstacles = obstacles + offset;
  device uchar* game_occupied = occupied + offset;
  device uint* game_queue = queue + offset;
  device uint* game_free_cells = free_cells + offset;
  device uint* game_visited = visited + offset;
  device uchar* game_masks = masks + index * 3;
  device StepResult& step_result = result[result_offset + index];
  if (state.status != kRunning) {
    step_result = {kAlreadyFinished, 0, 1};
    return;
  }

  uint action = actions[action_offset + index];
  uint next_direction = turned_direction(state.direction, action);
  uint head = game_body[0];
  int x = int(head % state.width) + direction_x(next_direction);
  int y = int(head / state.width) + direction_y(next_direction);
  bool inside = x >= 0 && y >= 0 && x < int(state.width) &&
                y < int(state.height);
  int destination = inside ? y * int(state.width) + x : -1;
  bool ate_food = inside && destination == state.food;
  state.direction = next_direction;
  ++state.steps;

  if (!inside) {
    if (!ate_food) {
      ++state.stepsSinceFood;
    }
    state.status = kLost;
    state.endReason = int(kHitWall);
    step_result = {kHitWall, 0, 1};
    write_safe_actions(state, game_body, game_obstacles, game_occupied,
                       game_masks);
    return;
  }

  uint destination_index = uint(destination);
  if (game_obstacles[destination_index] != 0) {
    if (!ate_food) {
      ++state.stepsSinceFood;
    }
    state.status = kLost;
    state.endReason = int(kHitObstacle);
    step_result = {kHitObstacle, 0, 1};
    write_safe_actions(state, game_body, game_obstacles, game_occupied,
                       game_masks);
    return;
  }

  build_occupancy(state, game_body, game_obstacles, game_occupied);
  bool moving_into_tail =
      !ate_food && destination_index == game_body[state.snakeLength - 1];
  if (game_occupied[destination_index] != 0 && !moving_into_tail) {
    if (!ate_food) {
      ++state.stepsSinceFood;
    }
    state.status = kLost;
    state.endReason = int(kHitSnake);
    step_result = {kHitSnake, 0, 1};
    write_safe_actions(state, game_body, game_obstacles, game_occupied,
                       game_masks);
    return;
  }

  uint old_length = state.snakeLength;
  if (ate_food) {
    for (uint segment = old_length; segment > 0; --segment) {
      game_body[segment] = game_body[segment - 1];
    }
    game_body[0] = destination_index;
    state.snakeLength = old_length + 1;
    ++state.score;
    state.stepsSinceFood = 0;
    state.food = -1;

    build_occupancy(state, game_body, game_obstacles, game_occupied);
    uint free_count = collect_reachable(
        state, game_body, game_obstacles, game_occupied, game_queue,
        game_free_cells, game_visited);
    state.reachableFreeCount = free_count;
    uint unoccupied_count = 0;
    uint cell_count = state.width * state.height;
    for (uint cell = 0; cell < cell_count; ++cell) {
      if (game_obstacles[cell] == 0 && game_occupied[cell] == 0) {
        ++unoccupied_count;
      }
    }
    if (unoccupied_count == 0) {
      state.status = kWon;
      state.endReason = int(kWonEvent);
      step_result = {kWonEvent, 1, 1};
    } else if (free_count == 0) {
      state.status = kLost;
      state.endReason = int(kTrapped);
      step_result = {kTrapped, 1, 1};
    } else {
      state.food = int(game_free_cells[random_index(state, free_count)]);
      step_result = {kAteFood, 1, 0};
    }
  } else {
    for (uint segment = old_length - 1; segment > 0; --segment) {
      game_body[segment] = game_body[segment - 1];
    }
    game_body[0] = destination_index;
    ++state.stepsSinceFood;
    build_occupancy(state, game_body, game_obstacles, game_occupied);
    uint free_count = collect_reachable(
        state, game_body, game_obstacles, game_occupied, game_queue,
        game_free_cells, game_visited);
    state.reachableFreeCount = free_count;
    if (free_count == 0) {
      state.status = kLost;
      state.endReason = int(kTrapped);
      step_result = {kTrapped, 0, 1};
    } else if (state.starvationLimit > 0 &&
               state.stepsSinceFood >= state.starvationLimit) {
      state.status = kLost;
      state.endReason = int(kStarved);
      step_result = {kStarved, 0, 1};
    } else {
      step_result = {kMoved, 0, 0};
    }
  }
  write_safe_actions(state, game_body, game_obstacles, game_occupied,
                     game_masks);
}

kernel void vector_add(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* result [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
  if (index < count) {
    result[index] = left[index] + right[index];
  }
}

inline ulong next_policy_random(device ulong& state) {
  ulong value = (state += kRandomIncrement);
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ul;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebul;
  return value ^ (value >> 31);
}

kernel void sample_policy_actions(
    device const float* logits [[buffer(0)]],
    device const uchar* masks [[buffer(1)]],
    device ulong* random_states [[buffer(2)]],
    device uint* actions [[buffer(3)]],
    device float* action_one_hot [[buffer(4)]],
    device float* old_log_probabilities [[buffer(5)]],
    device float* policy_valid [[buffer(6)]],
    constant uint& environment_count [[buffer(7)]],
    constant uint& deterministic [[buffer(8)]],
    uint environment [[thread_position_in_grid]]) {
  if (environment >= environment_count) {
    return;
  }
  uint offset = environment * 3;
  float maximum = -INFINITY;
  uint safe_count = 0;
  for (uint action = 0; action < 3; ++action) {
    action_one_hot[offset + action] = 0.0f;
    if (masks[offset + action] != 0) {
      maximum = max(maximum, logits[offset + action]);
      ++safe_count;
    }
  }
  if (safe_count == 0) {
    actions[environment] = 1;
    action_one_hot[offset + 1] = 1.0f;
    old_log_probabilities[environment] = 0.0f;
    policy_valid[environment] = 0.0f;
    return;
  }

  float weights[3];
  float total = 0.0f;
  for (uint action = 0; action < 3; ++action) {
    weights[action] = masks[offset + action] != 0
                          ? exp(logits[offset + action] - maximum)
                          : 0.0f;
    total += weights[action];
  }
  uint selected = 0;
  uint last_safe = 0;
  if (deterministic != 0) {
    float bestLogit = -INFINITY;
    for (uint action = 0; action < 3; ++action) {
      if (masks[offset + action] != 0 &&
          logits[offset + action] > bestLogit) {
        bestLogit = logits[offset + action];
        selected = action;
      }
    }
  } else {
    float sample =
        float(next_policy_random(random_states[environment]) >> 40) *
        (1.0f / 16777216.0f);
    float cumulative = 0.0f;
    for (uint action = 0; action < 3; ++action) {
      if (weights[action] == 0.0f) {
        continue;
      }
      last_safe = action;
      cumulative += weights[action] / total;
      if (sample < cumulative) {
        selected = action;
        break;
      }
      selected = last_safe;
    }
  }
  actions[environment] = selected;
  action_one_hot[offset + selected] = 1.0f;
  old_log_probabilities[environment] =
      log(max(weights[selected] / total, 1.0e-12f));
  policy_valid[environment] = 1.0f;
}

kernel void encode_observations(
    device const GameState* states [[buffer(0)]],
    device const uint* body [[buffer(1)]],
    device const uchar* obstacles [[buffer(2)]],
    device uchar* grids [[buffer(3)]],
    device float* features [[buffer(4)]],
    constant uint& environment_count [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
  constexpr uint side = 11;
  constexpr uint cell_count = side * side;
  constexpr uint channel_count = 6;
  constexpr uint feature_count = 11;
  uint environment = index / cell_count;
  uint pixel = index % cell_count;
  if (environment >= environment_count) {
    return;
  }

  device const GameState& state = states[environment];
  uint body_offset = environment * kMaximumCells;
  uint board_offset = environment * channel_count * cell_count;
  uint local_x = pixel % side;
  uint local_y = pixel / side;
  int local_dx = int(local_x) - 5;
  int local_dy = int(local_y) - 5;
  uint head = body[body_offset];
  int head_x = int(head % state.width);
  int head_y = int(head / state.width);
  int world_dx = local_dx;
  int world_dy = local_dy;
  if (state.direction == 1) {
    world_dx = -local_dy;
    world_dy = local_dx;
  } else if (state.direction == 2) {
    world_dx = -local_dx;
    world_dy = -local_dy;
  } else if (state.direction == 3) {
    world_dx = local_dy;
    world_dy = -local_dx;
  }
  int x = head_x + world_dx;
  int y = head_y + world_dy;
  bool inside = x >= 0 && y >= 0 && x < int(state.width) &&
                y < int(state.height);
  grids[board_offset + pixel] = inside ? 0 : 1;
  for (uint channel = 1; channel < channel_count; ++channel) {
    grids[board_offset + channel * cell_count + pixel] = 0;
  }
  if (inside) {
    uint cell = uint(y) * state.width + uint(x);
    uint board_cell_offset = environment * kMaximumCells;
    if (obstacles[board_cell_offset + cell] != 0) {
      grids[board_offset + cell_count + pixel] = 1;
    } else {
      for (uint segment = 0; segment < state.snakeLength; ++segment) {
        if (body[body_offset + segment] == cell) {
          uint channel = segment == 0 ? 5 :
                         segment + 1 == state.snakeLength ? 3 : 2;
          grids[board_offset + channel * cell_count + pixel] = 1;
          break;
        }
      }
      if (int(cell) == state.food) {
        grids[board_offset + 4 * cell_count + pixel] = 1;
      }
    }
  }

  if (pixel != 0) {
    return;
  }
  uint feature_offset = environment * feature_count;
  for (uint feature = 0; feature < feature_count; ++feature) {
    features[feature_offset + feature] = 0.0f;
  }
  float largest_dimension = float(max(state.width, state.height));
  float total_cells = float(state.width * state.height);
  if (state.food >= 0) {
    int food_x = state.food % int(state.width);
    int food_y = state.food / int(state.width);
    int dx = food_x - head_x;
    int dy = food_y - head_y;
    int forward_x = dx;
    int forward_y = dy;
    if (state.direction == 1) {
      forward_x = dy;
      forward_y = -dx;
    } else if (state.direction == 2) {
      forward_x = -dx;
      forward_y = -dy;
    } else if (state.direction == 3) {
      forward_x = -dy;
      forward_y = dx;
    }
    features[feature_offset] = float(forward_x) / largest_dimension;
    features[feature_offset + 1] = float(forward_y) / largest_dimension;
    features[feature_offset + 2] =
        float(abs(forward_x) + abs(forward_y)) /
        float(state.width + state.height);
    features[feature_offset + 3] =
        abs(forward_x) <= 5 && abs(forward_y) <= 5 ? 1.0f : 0.0f;
  }
  if (state.snakeLength > 1) {
    uint tail = body[body_offset + state.snakeLength - 1];
    uint before_tail = body[body_offset + state.snakeLength - 2];
    int dx = int(before_tail % state.width) - int(tail % state.width);
    int dy = int(before_tail / state.width) - int(tail / state.width);
    int forward_x = dx;
    int forward_y = dy;
    if (state.direction == 1) {
      forward_x = dy;
      forward_y = -dx;
    } else if (state.direction == 2) {
      forward_x = -dx;
      forward_y = -dy;
    } else if (state.direction == 3) {
      forward_x = -dy;
      forward_y = dx;
    }
    features[feature_offset + 4] = float(forward_x);
    features[feature_offset + 5] = float(forward_y);
  }
  features[feature_offset + 6] = float(state.snakeLength) / total_cells;
  features[feature_offset + 7] = float(state.reachableFreeCount) / total_cells;
  if (state.starvationLimit > 0) {
    features[feature_offset + 8] =
        min(float(state.stepsSinceFood) / float(state.starvationLimit), 1.0f);
  }
  features[feature_offset + 9] = float(state.width) / largest_dimension;
  features[feature_offset + 10] = float(state.height) / largest_dimension;
}
)metal";

std::string ErrorMessage(NSError* error, const char* operation) {
  if (error == nil) {
    return operation;
  }
  return std::string(operation) + ": " +
         error.localizedDescription.UTF8String;
}

struct KernelRuntime {
  KernelRuntime() {
    device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      throw std::runtime_error("No Metal device is available");
    }
    NSError* error = nil;
    NSString* source = [NSString stringWithUTF8String:kValidationKernel];
    library = [device newLibraryWithSource:source options:nil error:&error];
    if (library == nil) {
      throw std::runtime_error(
          ErrorMessage(error, "Could not compile Metal game kernels"));
    }
    safeActions = CreatePipeline(@"safe_actions");
    stepGame = CreatePipeline(@"step_game");
    samplePolicyActions = CreatePipeline(@"sample_policy_actions");
    encodeObservations = CreatePipeline(@"encode_observations");
    vectorAdd = CreatePipeline(@"vector_add");
  }

  id<MTLComputePipelineState> CreatePipeline(NSString* name) {
    NSError* error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (function == nil) {
      throw std::runtime_error(
          std::string("Metal kernel was not found: ") + name.UTF8String);
    }
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil) {
      throw std::runtime_error(
          ErrorMessage(error, "Could not create Metal game pipeline"));
    }
    return pipeline;
  }

  id<MTLDevice> device = nil;
  id<MTLLibrary> library = nil;
  id<MTLComputePipelineState> safeActions = nil;
  id<MTLComputePipelineState> stepGame = nil;
  id<MTLComputePipelineState> samplePolicyActions = nil;
  id<MTLComputePipelineState> encodeObservations = nil;
  id<MTLComputePipelineState> vectorAdd = nil;
};

std::shared_ptr<KernelRuntime> SharedKernelRuntime() {
  static std::mutex mutex;
  static std::shared_ptr<KernelRuntime> cached;
  std::lock_guard lock(mutex);
  if (!cached) {
    cached = std::make_shared<KernelRuntime>();
  }
  return cached;
}

}  // namespace

struct Game::Impl {
  explicit Impl(const snake::game::GameConfig& config) {
    snake::game::Game initialGame(config);
    const snake::game::GameState& initialState = initialGame.state();
    const std::size_t cellCount =
        static_cast<std::size_t>(config.width) *
        static_cast<std::size_t>(config.height);
    if (cellCount > kMaximumCells) {
      throw std::invalid_argument("Metal game boards cannot exceed 40 by 40");
    }

    state.width = static_cast<std::uint32_t>(config.width);
    state.height = static_cast<std::uint32_t>(config.height);
    state.snakeLength = static_cast<std::uint32_t>(initialState.snake.size());
    state.direction = static_cast<std::uint32_t>(initialState.direction);
    state.score = static_cast<std::uint32_t>(initialState.score);
    state.steps = static_cast<std::uint32_t>(initialState.steps);
    state.stepsSinceFood =
        static_cast<std::uint32_t>(initialState.stepsSinceFood);
    state.status = static_cast<std::uint32_t>(initialState.status);
    state.starvationLimit =
        static_cast<std::uint32_t>(config.starvationLimit);
    state.reachableFreeCount = static_cast<std::uint32_t>(
        initialGame.reachableFreeCellCount());
    state.rngState = config.seed;
    if (initialState.food.has_value()) {
      state.food = initialState.food->y * config.width +
                   initialState.food->x;
    }
    state.endReason = static_cast<std::int32_t>(initialState.endReason);
    if (!config.initialFood.has_value()) {
      ConsumeInitialFoodRandom(state.rngState,
                               initialGame.reachableFreeCellCount());
    }

    std::vector<std::uint32_t> body(kMaximumCells, 0);
    for (std::size_t index = 0; index < initialState.snake.size(); ++index) {
      const snake::game::Position position = initialState.snake[index];
      body[index] = static_cast<std::uint32_t>(
          position.y * config.width + position.x);
    }
    std::vector<std::uint8_t> obstacles(kMaximumCells, 0);
    for (const snake::game::Position obstacle : config.obstacles) {
      obstacles[static_cast<std::size_t>(obstacle.y * config.width +
                                         obstacle.x)] = 1;
    }

    @autoreleasepool {
      runtime = SharedKernelRuntime();
      device = runtime->device;
      safePipeline = runtime->safeActions;
      stepPipeline = runtime->stepGame;
      queue = [device newCommandQueue];
      stateBuffer = NewBuffer(device, &state, sizeof(state));
      bodyBuffer = NewBuffer(device, body.data(),
                             body.size() * sizeof(body.front()));
      obstacleBuffer = NewBuffer(device, obstacles.data(), obstacles.size());
      occupiedBuffer = NewBuffer(device, nullptr, kMaximumCells);
      queueBuffer = NewBuffer(
          device, nullptr, kMaximumCells * sizeof(std::uint32_t));
      freeCellsBuffer = NewBuffer(
          device, nullptr, kMaximumCells * sizeof(std::uint32_t));
      visitedBuffer = NewBuffer(
          device, nullptr, kMaximumCells * sizeof(std::uint32_t));
      maskBuffer = NewBuffer(device, nullptr, 3);
      resultBuffer = NewBuffer(device, nullptr, sizeof(MetalStepResult));
      actionBuffer = NewBuffer(device, nullptr, sizeof(std::uint32_t));
      if (queue == nil || stateBuffer == nil || bodyBuffer == nil ||
          obstacleBuffer == nil || occupiedBuffer == nil ||
          queueBuffer == nil || freeCellsBuffer == nil ||
          visitedBuffer == nil || maskBuffer == nil || resultBuffer == nil ||
          actionBuffer == nil) {
        throw std::runtime_error("Could not allocate Metal game resources");
      }
      DispatchSafeActions();
      WaitForLastCommand();
    }
  }

  static id<MTLBuffer> NewBuffer(id<MTLDevice> device, const void* data,
                                 NSUInteger length) {
    if (length == 0) {
      return nil;
    }
    if (data != nullptr) {
      return [device newBufferWithBytes:data
                                 length:length
                                options:MTLResourceStorageModeShared];
    }
    return [device newBufferWithLength:length
                               options:MTLResourceStorageModeShared];
  }

  void Encode(id<MTLComputePipelineState> pipeline,
              bool includeStepArguments, std::uint32_t action) {
    if (includeStepArguments) {
      *static_cast<std::uint32_t*>(actionBuffer.contents) = action;
    }
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    if (commandBuffer == nil) {
      throw std::runtime_error("Could not create Metal command buffer");
    }
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error("Could not create Metal compute encoder");
    }
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:stateBuffer offset:0 atIndex:0];
    [encoder setBuffer:bodyBuffer offset:0 atIndex:1];
    [encoder setBuffer:obstacleBuffer offset:0 atIndex:2];
    [encoder setBuffer:occupiedBuffer offset:0 atIndex:3];
    if (includeStepArguments) {
      [encoder setBuffer:queueBuffer offset:0 atIndex:4];
      [encoder setBuffer:freeCellsBuffer offset:0 atIndex:5];
      [encoder setBuffer:visitedBuffer offset:0 atIndex:6];
      [encoder setBuffer:maskBuffer offset:0 atIndex:7];
      [encoder setBuffer:resultBuffer offset:0 atIndex:8];
      [encoder setBuffer:actionBuffer offset:0 atIndex:9];
      const std::uint32_t environmentCount = 1;
      [encoder setBytes:&environmentCount
                 length:sizeof(environmentCount)
                atIndex:10];
      const std::uint32_t actionOffset = 0;
      const std::uint32_t resultOffset = 0;
      [encoder setBytes:&actionOffset
                 length:sizeof(actionOffset)
                atIndex:11];
      [encoder setBytes:&resultOffset
                 length:sizeof(resultOffset)
                atIndex:12];
    } else {
      [encoder setBuffer:maskBuffer offset:0 atIndex:4];
      const std::uint32_t environmentCount = 1;
      [encoder setBytes:&environmentCount
                 length:sizeof(environmentCount)
                atIndex:5];
    }
    [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    [commandBuffer commit];
    lastCommandBuffer = commandBuffer;
  }

  void DispatchSafeActions() { Encode(safePipeline, false, 0); }

  void WaitForLastCommand() const {
    if (lastCommandBuffer != nil) {
      [lastCommandBuffer waitUntilCompleted];
      if (lastCommandBuffer.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error(
            ErrorMessage(lastCommandBuffer.error, "Metal game kernel failed"));
      }
    }
  }

  snake::game::GameState ReadState() const {
    WaitForLastCommand();
    const auto* value =
        static_cast<const MetalGameState*>(stateBuffer.contents);
    snake::game::GameState result;
    result.direction =
        static_cast<snake::game::Direction>(value->direction);
    result.status = static_cast<snake::game::Status>(value->status);
    result.endReason = static_cast<snake::game::Event>(value->endReason);
    result.score = static_cast<int>(value->score);
    result.steps = static_cast<int>(value->steps);
    result.stepsSinceFood = static_cast<int>(value->stepsSinceFood);
    if (value->food >= 0) {
      result.food = snake::game::Position{
          value->food % static_cast<int>(value->width),
          value->food / static_cast<int>(value->width)};
    }
    const auto* body =
        static_cast<const std::uint32_t*>(bodyBuffer.contents);
    for (std::uint32_t index = 0; index < value->snakeLength; ++index) {
      const std::uint32_t cell = body[index];
      result.snake.push_back(
          {static_cast<int>(cell % value->width),
           static_cast<int>(cell / value->width)});
    }
    return result;
  }

  std::array<bool, 3> ReadSafeActions() {
    DispatchSafeActions();
    WaitForLastCommand();
    const auto* values =
        static_cast<const std::uint8_t*>(maskBuffer.contents);
    return {values[0] != 0, values[1] != 0, values[2] != 0};
  }

  MetalGameState state;
  std::shared_ptr<KernelRuntime> runtime;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLCommandBuffer> lastCommandBuffer = nil;
  id<MTLComputePipelineState> safePipeline = nil;
  id<MTLComputePipelineState> stepPipeline = nil;
  id<MTLBuffer> stateBuffer = nil;
  id<MTLBuffer> bodyBuffer = nil;
  id<MTLBuffer> obstacleBuffer = nil;
  id<MTLBuffer> occupiedBuffer = nil;
  id<MTLBuffer> queueBuffer = nil;
  id<MTLBuffer> freeCellsBuffer = nil;
  id<MTLBuffer> visitedBuffer = nil;
  id<MTLBuffer> maskBuffer = nil;
  id<MTLBuffer> resultBuffer = nil;
  id<MTLBuffer> actionBuffer = nil;
};

bool available() noexcept {
  return MTLCreateSystemDefaultDevice() != nil;
}

std::vector<float> addForValidation(std::span<const float> left,
                                   std::span<const float> right) {
  if (left.size() != right.size()) {
    throw std::invalid_argument("Metal validation inputs must have equal sizes");
  }
  if (left.empty()) {
    return {};
  }

  @autoreleasepool {
    const std::shared_ptr<KernelRuntime> runtime = SharedKernelRuntime();
    id<MTLDevice> device = runtime->device;
    id<MTLComputePipelineState> pipeline = runtime->vectorAdd;

    const NSUInteger byteCount = left.size_bytes();
    id<MTLBuffer> leftBuffer =
        [device newBufferWithBytes:left.data()
                            length:byteCount
                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> rightBuffer =
        [device newBufferWithBytes:right.data()
                            length:byteCount
                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> resultBuffer =
        [device newBufferWithLength:byteCount
                            options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (leftBuffer == nil || rightBuffer == nil || resultBuffer == nil ||
        queue == nil) {
      throw std::runtime_error("Could not allocate Metal validation resources");
    }

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (commandBuffer == nil || encoder == nil) {
      throw std::runtime_error("Could not encode Metal validation work");
    }
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:leftBuffer offset:0 atIndex:0];
    [encoder setBuffer:rightBuffer offset:0 atIndex:1];
    [encoder setBuffer:resultBuffer offset:0 atIndex:2];
    const std::uint32_t count = static_cast<std::uint32_t>(left.size());
    [encoder setBytes:&count length:sizeof(count) atIndex:3];
    const NSUInteger width =
        std::min<NSUInteger>(pipeline.maxTotalThreadsPerThreadgroup, 256);
    [encoder dispatchThreads:MTLSizeMake(left.size(), 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    if (commandBuffer.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error(
          ErrorMessage(commandBuffer.error, "Metal validation kernel failed"));
    }

    const auto* values =
        static_cast<const float*>(resultBuffer.contents);
    return {values, values + left.size()};
  }
}

Game::Game(const snake::game::GameConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

Game::~Game() = default;
Game::Game(Game&&) noexcept = default;
Game& Game::operator=(Game&&) noexcept = default;

snake::game::GameState Game::state() const {
  return impl_->ReadState();
}

std::array<bool, 3> Game::safeActions() const {
  return const_cast<Impl&>(*impl_).ReadSafeActions();
}

snake::game::StepResult Game::step(snake::game::Action action) {
  const std::uint32_t actionValue = static_cast<std::uint32_t>(action);
  if (actionValue > 2) {
    throw std::invalid_argument("Invalid snake action");
  }
  impl_->Encode(impl_->stepPipeline, true, actionValue);
  impl_->WaitForLastCommand();
  const auto* result =
      static_cast<const MetalStepResult*>(impl_->resultBuffer.contents);
  return {static_cast<snake::game::Event>(result->event),
          result->ateFood != 0, result->done != 0};
}

struct Batch::Impl {
  explicit Impl(std::span<const snake::game::GameConfig> configs)
      : environmentCount(static_cast<std::uint32_t>(configs.size())) {
    if (configs.empty() || configs.size() > 512) {
      throw std::invalid_argument(
          "Metal batches must contain between 1 and 512 games");
    }
    actionCapacity = configs.size();

    std::vector<MetalGameState> states(configs.size());
    std::vector<std::uint32_t> bodies(configs.size() * kMaximumCells, 0);
    std::vector<std::uint8_t> obstacles(configs.size() * kMaximumCells, 0);
    std::vector<std::uint64_t> policyRandomStates(configs.size());
    for (std::size_t gameIndex = 0; gameIndex < configs.size(); ++gameIndex) {
      const snake::game::Game cpuGame(configs[gameIndex]);
      const snake::game::GameState& cpuState = cpuGame.state();
      const snake::game::GameConfig& config = cpuGame.config();
      const std::size_t cellCount =
          static_cast<std::size_t>(config.width) *
          static_cast<std::size_t>(config.height);
      if (cellCount > kMaximumCells) {
        throw std::invalid_argument(
            "Metal game boards cannot exceed 40 by 40");
      }

      MetalGameState& state = states[gameIndex];
      policyRandomStates[gameIndex] =
          config.seed ^ 0x243f6a8885a308d3ULL;
      state.width = static_cast<std::uint32_t>(config.width);
      state.height = static_cast<std::uint32_t>(config.height);
      state.snakeLength = static_cast<std::uint32_t>(cpuState.snake.size());
      state.direction = static_cast<std::uint32_t>(cpuState.direction);
      state.score = static_cast<std::uint32_t>(cpuState.score);
      state.steps = static_cast<std::uint32_t>(cpuState.steps);
      state.stepsSinceFood =
          static_cast<std::uint32_t>(cpuState.stepsSinceFood);
      state.status = static_cast<std::uint32_t>(cpuState.status);
      state.starvationLimit =
          static_cast<std::uint32_t>(config.starvationLimit);
      state.reachableFreeCount = static_cast<std::uint32_t>(
          cpuGame.reachableFreeCellCount());
      state.rngState = config.seed;
      if (cpuState.food.has_value()) {
        state.food = cpuState.food->y * config.width + cpuState.food->x;
      }
      state.endReason = static_cast<std::int32_t>(cpuState.endReason);
      if (!config.initialFood.has_value()) {
        ConsumeInitialFoodRandom(state.rngState,
                                 cpuGame.reachableFreeCellCount());
      }

      const std::size_t offset = gameIndex * kMaximumCells;
      for (std::size_t segment = 0; segment < cpuState.snake.size(); ++segment) {
        const snake::game::Position position = cpuState.snake[segment];
        bodies[offset + segment] = static_cast<std::uint32_t>(
            position.y * config.width + position.x);
      }
      for (const snake::game::Position obstacle : config.obstacles) {
        obstacles[offset + static_cast<std::size_t>(
                              obstacle.y * config.width + obstacle.x)] = 1;
      }
    }

    @autoreleasepool {
      runtime = SharedKernelRuntime();
      device = runtime->device;
      safePipeline = runtime->safeActions;
      stepPipeline = runtime->stepGame;
      policyActionPipeline = runtime->samplePolicyActions;
      observationPipeline = runtime->encodeObservations;
      queue = [device newCommandQueue];
      stateBuffer = NewBuffer(device, states.data(),
                              states.size() * sizeof(states.front()));
      bodyBuffer = NewBuffer(device, bodies.data(),
                             bodies.size() * sizeof(bodies.front()));
      obstacleBuffer = NewBuffer(device, obstacles.data(), obstacles.size());
      occupiedBuffer = NewBuffer(device, nullptr, obstacles.size());
      queueBuffer = NewBuffer(
          device, nullptr, configs.size() * kMaximumCells *
                               sizeof(std::uint32_t));
      freeCellsBuffer = NewBuffer(
          device, nullptr, configs.size() * kMaximumCells *
                               sizeof(std::uint32_t));
      visitedBuffer = NewBuffer(
          device, nullptr, configs.size() * kMaximumCells *
                               sizeof(std::uint32_t));
      maskBuffer = NewBuffer(device, nullptr, configs.size() * 3);
      resultBuffer = NewBuffer(device, nullptr,
                               configs.size() * sizeof(MetalStepResult));
      actionBuffer = NewBuffer(device, nullptr,
                               configs.size() * sizeof(std::uint32_t));
      gridBuffer = NewBuffer(
          device, nullptr, configs.size() * 6 * 11 * 11);
      featureBuffer = NewBuffer(
          device, nullptr, configs.size() * 11 * sizeof(float));
      policyRandomBuffer = NewBuffer(
          device, policyRandomStates.data(),
          policyRandomStates.size() * sizeof(std::uint64_t));
      actionOneHotBuffer =
          NewBuffer(device, nullptr, configs.size() * 3 * sizeof(float));
      oldLogProbabilityBuffer =
          NewBuffer(device, nullptr, configs.size() * sizeof(float));
      policyValidBuffer =
          NewBuffer(device, nullptr, configs.size() * sizeof(float));
      if (queue == nil || stateBuffer == nil || bodyBuffer == nil ||
          obstacleBuffer == nil || occupiedBuffer == nil ||
          queueBuffer == nil || freeCellsBuffer == nil ||
          visitedBuffer == nil || maskBuffer == nil || resultBuffer == nil ||
          actionBuffer == nil || gridBuffer == nil || featureBuffer == nil ||
          policyRandomBuffer == nil || actionOneHotBuffer == nil ||
          oldLogProbabilityBuffer == nil || policyValidBuffer == nil) {
        throw std::runtime_error("Could not allocate Metal batch resources");
      }
      Dispatch(safePipeline, false);
      Wait();
    }
  }

  static id<MTLBuffer> NewBuffer(id<MTLDevice> device, const void* data,
                                 NSUInteger length) {
    if (length == 0) {
      return nil;
    }
    if (data != nullptr) {
      return [device newBufferWithBytes:data
                                 length:length
                                options:MTLResourceStorageModeShared];
    }
    return [device newBufferWithLength:length
                               options:MTLResourceStorageModeShared];
  }

  id<MTLCommandBuffer> BeginCommandBuffer() {
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    if (commandBuffer == nil) {
      throw std::runtime_error("Could not create Metal batch command buffer");
    }
    lastCommandBuffer = commandBuffer;
    return commandBuffer;
  }

  void ValidateCommandBuffer(id<MTLCommandBuffer> commandBuffer) const {
    if (commandBuffer == nil || commandBuffer.commandQueue != queue) {
      throw std::invalid_argument(
          "Metal command buffer must belong to this batch command queue");
    }
  }

  void CommitCommandBuffer(id<MTLCommandBuffer> commandBuffer) {
    ValidateCommandBuffer(commandBuffer);
    [commandBuffer commit];
    lastCommandBuffer = commandBuffer;
  }

  void Dispatch(id<MTLComputePipelineState> pipeline, bool includeStep,
                id<MTLCommandBuffer> commandBuffer = nil) {
    const bool ownsCommandBuffer = commandBuffer == nil;
    if (ownsCommandBuffer) {
      commandBuffer = BeginCommandBuffer();
    }
    ValidateCommandBuffer(commandBuffer);
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error("Could not create Metal batch compute encoder");
    }
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:stateBuffer offset:0 atIndex:0];
    [encoder setBuffer:bodyBuffer offset:0 atIndex:1];
    [encoder setBuffer:obstacleBuffer offset:0 atIndex:2];
    [encoder setBuffer:occupiedBuffer offset:0 atIndex:3];
    if (includeStep) {
      [encoder setBuffer:queueBuffer offset:0 atIndex:4];
      [encoder setBuffer:freeCellsBuffer offset:0 atIndex:5];
      [encoder setBuffer:visitedBuffer offset:0 atIndex:6];
      [encoder setBuffer:maskBuffer offset:0 atIndex:7];
      [encoder setBuffer:resultBuffer offset:0 atIndex:8];
      [encoder setBuffer:actionBuffer offset:0 atIndex:9];
      [encoder setBytes:&environmentCount
                 length:sizeof(environmentCount)
                atIndex:10];
      const std::uint32_t actionOffset = 0;
      const std::uint32_t resultOffset = 0;
      [encoder setBytes:&actionOffset
                 length:sizeof(actionOffset)
                atIndex:11];
      [encoder setBytes:&resultOffset
                 length:sizeof(resultOffset)
                atIndex:12];
    } else {
      [encoder setBuffer:maskBuffer offset:0 atIndex:4];
      [encoder setBytes:&environmentCount
                 length:sizeof(environmentCount)
                atIndex:5];
    }
    const NSUInteger width = std::min<NSUInteger>(
        pipeline.maxTotalThreadsPerThreadgroup, environmentCount);
    [encoder dispatchThreads:MTLSizeMake(environmentCount, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    if (ownsCommandBuffer) {
      CommitCommandBuffer(commandBuffer);
    }
  }

  void DispatchObservations(id<MTLCommandBuffer> commandBuffer = nil) {
    const bool ownsCommandBuffer = commandBuffer == nil;
    if (ownsCommandBuffer) {
      commandBuffer = BeginCommandBuffer();
    }
    ValidateCommandBuffer(commandBuffer);
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error(
          "Could not create Metal observation compute encoder");
    }
    [encoder setComputePipelineState:observationPipeline];
    [encoder setBuffer:stateBuffer offset:0 atIndex:0];
    [encoder setBuffer:bodyBuffer offset:0 atIndex:1];
    [encoder setBuffer:obstacleBuffer offset:0 atIndex:2];
    [encoder setBuffer:gridBuffer offset:0 atIndex:3];
    [encoder setBuffer:featureBuffer offset:0 atIndex:4];
    [encoder setBytes:&environmentCount
               length:sizeof(environmentCount)
              atIndex:5];
    const NSUInteger workItems =
        static_cast<NSUInteger>(environmentCount) * 11U * 11U;
    const NSUInteger width = std::min<NSUInteger>(
        observationPipeline.maxTotalThreadsPerThreadgroup, 256);
    [encoder dispatchThreads:MTLSizeMake(workItems, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    if (ownsCommandBuffer) {
      CommitCommandBuffer(commandBuffer);
    }
  }

  void DispatchPolicyActions(id<MTLBuffer> logits, bool deterministic,
                             id<MTLCommandBuffer> commandBuffer = nil) {
    if (logits == nil ||
        logits.length < static_cast<NSUInteger>(environmentCount) * 3U *
                            sizeof(float) ||
        logits.device != device) {
      throw std::invalid_argument("Invalid or undersized Metal policy logits");
    }
    const bool ownsCommandBuffer = commandBuffer == nil;
    if (ownsCommandBuffer) {
      commandBuffer = BeginCommandBuffer();
    }
    ValidateCommandBuffer(commandBuffer);
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error(
          "Could not create Metal policy sampling encoder");
    }
    [encoder setComputePipelineState:policyActionPipeline];
    [encoder setBuffer:logits offset:0 atIndex:0];
    [encoder setBuffer:maskBuffer offset:0 atIndex:1];
    [encoder setBuffer:policyRandomBuffer offset:0 atIndex:2];
    [encoder setBuffer:actionBuffer offset:0 atIndex:3];
    [encoder setBuffer:actionOneHotBuffer offset:0 atIndex:4];
    [encoder setBuffer:oldLogProbabilityBuffer offset:0 atIndex:5];
    [encoder setBuffer:policyValidBuffer offset:0 atIndex:6];
    [encoder setBytes:&environmentCount
               length:sizeof(environmentCount)
              atIndex:7];
    const std::uint32_t deterministicValue = deterministic ? 1U : 0U;
    [encoder setBytes:&deterministicValue
               length:sizeof(deterministicValue)
              atIndex:8];
    const NSUInteger width = std::min<NSUInteger>(
        policyActionPipeline.maxTotalThreadsPerThreadgroup, environmentCount);
    [encoder dispatchThreads:MTLSizeMake(environmentCount, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    if (ownsCommandBuffer) {
      CommitCommandBuffer(commandBuffer);
    }
  }

  void EnsureSequenceCapacity(std::size_t required) {
    if (required <= actionCapacity) {
      return;
    }
    Wait();
    id<MTLBuffer> newActions =
        NewBuffer(device, nullptr, required * sizeof(std::uint32_t));
    id<MTLBuffer> newResults =
        NewBuffer(device, nullptr, required * sizeof(MetalStepResult));
    if (newActions == nil || newResults == nil) {
      throw std::runtime_error(
          "Could not grow Metal rollout action/result buffers");
    }
    actionBuffer = newActions;
    resultBuffer = newResults;
    actionCapacity = required;
  }

  void DispatchSequence(std::size_t stepCount) {
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    if (commandBuffer == nil) {
      throw std::runtime_error("Could not create Metal rollout command buffer");
    }
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error("Could not create Metal rollout encoder");
    }
    [encoder setComputePipelineState:stepPipeline];
    [encoder setBuffer:stateBuffer offset:0 atIndex:0];
    [encoder setBuffer:bodyBuffer offset:0 atIndex:1];
    [encoder setBuffer:obstacleBuffer offset:0 atIndex:2];
    [encoder setBuffer:occupiedBuffer offset:0 atIndex:3];
    [encoder setBuffer:queueBuffer offset:0 atIndex:4];
    [encoder setBuffer:freeCellsBuffer offset:0 atIndex:5];
    [encoder setBuffer:visitedBuffer offset:0 atIndex:6];
    [encoder setBuffer:maskBuffer offset:0 atIndex:7];
    [encoder setBuffer:resultBuffer offset:0 atIndex:8];
    [encoder setBuffer:actionBuffer offset:0 atIndex:9];
    [encoder setBytes:&environmentCount
               length:sizeof(environmentCount)
              atIndex:10];
    const NSUInteger width = std::min<NSUInteger>(
        stepPipeline.maxTotalThreadsPerThreadgroup, environmentCount);
    for (std::size_t step = 0; step < stepCount; ++step) {
      const auto offset =
          static_cast<std::uint32_t>(step * environmentCount);
      [encoder setBytes:&offset length:sizeof(offset) atIndex:11];
      [encoder setBytes:&offset length:sizeof(offset) atIndex:12];
      [encoder dispatchThreads:MTLSizeMake(environmentCount, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
      if (step + 1 < stepCount) {
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }
    }
    [encoder endEncoding];
    [commandBuffer commit];
    lastCommandBuffer = commandBuffer;
  }

  std::vector<std::uint64_t> PolicyRandomStates() {
    Wait();
    const auto* states =
        static_cast<const std::uint64_t*>(policyRandomBuffer.contents);
    return {states, states + environmentCount};
  }

  void RestorePolicyRandomStates(std::span<const std::uint64_t> states) {
    if (states.size() > 512) {
      throw std::invalid_argument(
          "Metal policy RNG state count exceeds the supported batch size");
    }
    Wait();
    const std::size_t restoredCount =
        std::min(states.size(), static_cast<std::size_t>(environmentCount));
    std::copy_n(states.begin(), restoredCount,
                static_cast<std::uint64_t*>(policyRandomBuffer.contents));
  }

  void Wait() const {
    if (lastCommandBuffer == nil) {
      return;
    }
    [lastCommandBuffer waitUntilCompleted];
    if (lastCommandBuffer.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error(
          ErrorMessage(lastCommandBuffer.error, "Metal batch kernel failed"));
    }
  }

  void Reset(std::size_t gameIndex,
             const snake::game::GameConfig& gameConfig) {
    if (gameIndex >= environmentCount) {
      throw std::out_of_range("Metal batch environment index is out of range");
    }
    const snake::game::Game cpuGame(gameConfig);
    const snake::game::GameState& cpuState = cpuGame.state();
    const snake::game::GameConfig& config = cpuGame.config();
    const std::size_t cellCount =
        static_cast<std::size_t>(config.width) *
        static_cast<std::size_t>(config.height);
    if (cellCount > kMaximumCells) {
      throw std::invalid_argument("Metal game boards cannot exceed 40 by 40");
    }

    MetalGameState state;
    state.width = static_cast<std::uint32_t>(config.width);
    state.height = static_cast<std::uint32_t>(config.height);
    state.snakeLength = static_cast<std::uint32_t>(cpuState.snake.size());
    state.direction = static_cast<std::uint32_t>(cpuState.direction);
    state.score = static_cast<std::uint32_t>(cpuState.score);
    state.steps = static_cast<std::uint32_t>(cpuState.steps);
    state.stepsSinceFood =
        static_cast<std::uint32_t>(cpuState.stepsSinceFood);
    state.status = static_cast<std::uint32_t>(cpuState.status);
    state.starvationLimit =
        static_cast<std::uint32_t>(config.starvationLimit);
    state.reachableFreeCount = static_cast<std::uint32_t>(
        cpuGame.reachableFreeCellCount());
    state.rngState = config.seed;
    if (cpuState.food.has_value()) {
      state.food = cpuState.food->y * config.width + cpuState.food->x;
    }
    state.endReason = static_cast<std::int32_t>(cpuState.endReason);
    if (!config.initialFood.has_value()) {
      ConsumeInitialFoodRandom(state.rngState,
                               cpuGame.reachableFreeCellCount());
    }

    Wait();
    auto* states = static_cast<MetalGameState*>(stateBuffer.contents);
    states[gameIndex] = state;
    const std::size_t offset = gameIndex * kMaximumCells;
    auto* bodies = static_cast<std::uint32_t*>(bodyBuffer.contents);
    std::fill_n(bodies + offset, kMaximumCells, 0);
    for (std::size_t segment = 0; segment < cpuState.snake.size(); ++segment) {
      const snake::game::Position position = cpuState.snake[segment];
      bodies[offset + segment] = static_cast<std::uint32_t>(
          position.y * config.width + position.x);
    }
    auto* obstacleCells =
        static_cast<std::uint8_t*>(obstacleBuffer.contents);
    std::fill_n(obstacleCells + offset, kMaximumCells, 0);
    for (const snake::game::Position obstacle : config.obstacles) {
      obstacleCells[offset + static_cast<std::size_t>(
                                 obstacle.y * config.width + obstacle.x)] = 1;
    }
    Dispatch(safePipeline, false);
    Wait();
  }

  void RunSequence(std::span<const snake::game::Action> actions,
                   std::size_t stepCount) {
    const std::size_t count = environmentCount;
    if (stepCount == 0) {
      if (!actions.empty()) {
        throw std::invalid_argument(
            "A zero-step Metal sequence cannot contain actions");
      }
      return;
    }
    if (stepCount > std::numeric_limits<std::size_t>::max() / count ||
        actions.size() != stepCount * count) {
      throw std::invalid_argument(
          "Metal action sequence must contain one action per game and step");
    }
    if (actions.size() > 262144) {
      throw std::invalid_argument(
          "Metal action sequence exceeds the supported rollout capacity");
    }
    std::vector<std::uint32_t> packedActions(actions.size());
    for (std::size_t index = 0; index < actions.size(); ++index) {
      packedActions[index] = static_cast<std::uint32_t>(actions[index]);
      if (packedActions[index] > 2) {
        throw std::invalid_argument("Invalid snake action");
      }
    }
    EnsureSequenceCapacity(actions.size());
    Wait();
    std::copy(packedActions.begin(), packedActions.end(),
              static_cast<std::uint32_t*>(actionBuffer.contents));
    DispatchSequence(stepCount);
    Wait();
  }

  std::vector<snake::game::GameState> ReadStates() const {
    Wait();
    const auto* stateValues =
        static_cast<const MetalGameState*>(stateBuffer.contents);
    const auto* bodyValues =
        static_cast<const std::uint32_t*>(bodyBuffer.contents);
    std::vector<snake::game::GameState> output(environmentCount);
    for (std::uint32_t gameIndex = 0; gameIndex < environmentCount;
         ++gameIndex) {
      const MetalGameState& value = stateValues[gameIndex];
      snake::game::GameState& state = output[gameIndex];
      state.direction =
          static_cast<snake::game::Direction>(value.direction);
      state.status = static_cast<snake::game::Status>(value.status);
      state.endReason = static_cast<snake::game::Event>(value.endReason);
      state.score = static_cast<int>(value.score);
      state.steps = static_cast<int>(value.steps);
      state.stepsSinceFood = static_cast<int>(value.stepsSinceFood);
      if (value.food >= 0) {
        state.food = snake::game::Position{
            value.food % static_cast<int>(value.width),
            value.food / static_cast<int>(value.width)};
      }
      const std::size_t offset =
          static_cast<std::size_t>(gameIndex) * kMaximumCells;
      for (std::uint32_t segment = 0; segment < value.snakeLength; ++segment) {
        const std::uint32_t cell = bodyValues[offset + segment];
        state.snake.push_back(
            {static_cast<int>(cell % value.width),
             static_cast<int>(cell / value.width)});
      }
    }
    return output;
  }

  std::uint32_t environmentCount;
  std::shared_ptr<KernelRuntime> runtime;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLCommandBuffer> lastCommandBuffer = nil;
  id<MTLComputePipelineState> safePipeline = nil;
  id<MTLComputePipelineState> stepPipeline = nil;
  id<MTLComputePipelineState> policyActionPipeline = nil;
  id<MTLComputePipelineState> observationPipeline = nil;
  id<MTLBuffer> stateBuffer = nil;
  id<MTLBuffer> bodyBuffer = nil;
  id<MTLBuffer> obstacleBuffer = nil;
  id<MTLBuffer> occupiedBuffer = nil;
  id<MTLBuffer> queueBuffer = nil;
  id<MTLBuffer> freeCellsBuffer = nil;
  id<MTLBuffer> visitedBuffer = nil;
  id<MTLBuffer> maskBuffer = nil;
  id<MTLBuffer> resultBuffer = nil;
  id<MTLBuffer> actionBuffer = nil;
  id<MTLBuffer> gridBuffer = nil;
  id<MTLBuffer> featureBuffer = nil;
  id<MTLBuffer> policyRandomBuffer = nil;
  id<MTLBuffer> actionOneHotBuffer = nil;
  id<MTLBuffer> oldLogProbabilityBuffer = nil;
  id<MTLBuffer> policyValidBuffer = nil;
  std::size_t actionCapacity = 0;
};

Batch::Batch(std::span<const snake::game::GameConfig> configs)
    : impl_(std::make_unique<Impl>(configs)) {}

Batch::~Batch() = default;
Batch::Batch(Batch&&) noexcept = default;
Batch& Batch::operator=(Batch&&) noexcept = default;

std::size_t Batch::size() const noexcept { return impl_->environmentCount; }

void* Batch::beginCommandBuffer() {
  if (!impl_) {
    throw std::logic_error("Metal batch has been moved from");
  }
  MPSCommandBuffer* commandBuffer = [MPSCommandBuffer
      commandBufferWithCommandBuffer:impl_->BeginCommandBuffer()];
  impl_->lastCommandBuffer = commandBuffer;
  return (__bridge void*)commandBuffer;
}

void Batch::commitCommandBuffer(void* commandBuffer) {
  if (!impl_) {
    throw std::logic_error("Metal batch has been moved from");
  }
  impl_->CommitCommandBuffer((__bridge id<MTLCommandBuffer>)commandBuffer);
}

std::vector<snake::game::GameState> Batch::states() const {
  return impl_->ReadStates();
}

DeviceObservationBuffers Batch::deviceObservationBuffers(void* commandBufferPointer) {
  const bool ownsCommandBuffer = commandBufferPointer == nullptr;
  id<MTLCommandBuffer> commandBuffer =
      ownsCommandBuffer ? impl_->BeginCommandBuffer()
                        : (__bridge id<MTLCommandBuffer>)commandBufferPointer;
  impl_->ValidateCommandBuffer(commandBuffer);
  impl_->DispatchObservations(commandBuffer);
  impl_->Dispatch(impl_->safePipeline, false, commandBuffer);
  if (ownsCommandBuffer) {
    impl_->CommitCommandBuffer(commandBuffer);
  }
  return {
      impl_->environmentCount,
      (__bridge void*)impl_->device,
      (__bridge void*)impl_->queue,
      (__bridge void*)impl_->stateBuffer,
      (__bridge void*)impl_->gridBuffer,
      (__bridge void*)impl_->featureBuffer,
      (__bridge void*)impl_->maskBuffer,
  };
}

DevicePolicyActionBuffers Batch::samplePolicyActions(void* logits,
                                                     bool deterministic,
                                                     void* commandBuffer) {
  id<MTLBuffer> logitsBuffer = (__bridge id<MTLBuffer>)logits;
  impl_->DispatchPolicyActions(
      logitsBuffer, deterministic,
      (__bridge id<MTLCommandBuffer>)commandBuffer);
  return {
      (__bridge void*)impl_->actionBuffer,
      (__bridge void*)impl_->actionOneHotBuffer,
      (__bridge void*)impl_->oldLogProbabilityBuffer,
      (__bridge void*)impl_->policyValidBuffer,
  };
}

std::vector<snake::game::StepResult> Batch::stepFromDeviceActions() {
  enqueueStepFromDeviceActions();
  return waitForStepResults();
}

void Batch::enqueueStepFromDeviceActions(void* commandBuffer) {
  impl_->Dispatch(impl_->stepPipeline, true,
                  (__bridge id<MTLCommandBuffer>)commandBuffer);
}

DeviceStepResultBuffer Batch::deviceStepResultBuffer() const {
  return {
      impl_->environmentCount,
      (__bridge void*)impl_->resultBuffer,
  };
}

std::vector<snake::game::StepResult> Batch::waitForStepResults() {
  impl_->Wait();
  const auto* results =
      static_cast<const MetalStepResult*>(impl_->resultBuffer.contents);
  std::vector<snake::game::StepResult> output(impl_->environmentCount);
  for (std::size_t index = 0; index < output.size(); ++index) {
    output[index] = {
        static_cast<snake::game::Event>(results[index].event),
        results[index].ateFood != 0, results[index].done != 0};
  }
  return output;
}

std::vector<std::uint8_t> Batch::terminalEnvironments() {
  impl_->Wait();
  const auto* states =
      static_cast<const MetalGameState*>(impl_->stateBuffer.contents);
  std::vector<std::uint8_t> terminal(impl_->environmentCount);
  for (std::size_t index = 0; index < terminal.size(); ++index) {
    terminal[index] =
        states[index].status != static_cast<std::uint32_t>(
                                    snake::game::Status::Running)
            ? 1U
            : 0U;
  }
  return terminal;
}

std::vector<std::uint64_t> Batch::policyRandomStates() {
  return impl_->PolicyRandomStates();
}

void Batch::restorePolicyRandomStates(std::span<const std::uint64_t> states) {
  impl_->RestorePolicyRandomStates(states);
}

void Batch::synchronize() { impl_->Wait(); }

ObservationBatch Batch::observations() {
  impl_->DispatchObservations();
  impl_->Wait();
  const std::size_t count = impl_->environmentCount;
  const std::size_t gridSize = count * 6 * 11 * 11;
  const std::size_t featureSize = count * 11;
  const auto* grids = static_cast<const std::uint8_t*>(
      impl_->gridBuffer.contents);
  const auto* features =
      static_cast<const float*>(impl_->featureBuffer.contents);
  const auto masks = safeActions();
  ObservationBatch result;
  result.environmentCount = count;
  result.grids.assign(grids, grids + gridSize);
  result.features.assign(features, features + featureSize);
  result.actionMasks.reserve(count * 3);
  for (const auto& mask : masks) {
    for (const bool safe : mask) {
      result.actionMasks.push_back(safe ? 1U : 0U);
    }
  }
  return result;
}

std::vector<std::array<bool, 3>> Batch::safeActions() {
  impl_->Dispatch(impl_->safePipeline, false);
  impl_->Wait();
  const auto* values =
      static_cast<const std::uint8_t*>(impl_->maskBuffer.contents);
  std::vector<std::array<bool, 3>> output(impl_->environmentCount);
  for (std::size_t gameIndex = 0; gameIndex < output.size(); ++gameIndex) {
    for (std::size_t action = 0; action < output[gameIndex].size(); ++action) {
      output[gameIndex][action] =
          values[gameIndex * output[gameIndex].size() + action] != 0;
    }
  }
  return output;
}

void Batch::reset(std::size_t environment,
                  const snake::game::GameConfig& config) {
  impl_->Reset(environment, config);
}

std::vector<snake::game::StepResult> Batch::step(
    std::span<const snake::game::Action> actions) {
  return stepSequence(actions, 1);
}

std::vector<snake::game::StepResult> Batch::stepSequence(
    std::span<const snake::game::Action> actions, std::size_t stepCount) {
  impl_->RunSequence(actions, stepCount);
  const auto* resultValues =
      static_cast<const MetalStepResult*>(impl_->resultBuffer.contents);
  std::vector<snake::game::StepResult> output(actions.size());
  for (std::size_t index = 0; index < output.size(); ++index) {
    output[index] = {
        static_cast<snake::game::Event>(resultValues[index].event),
        resultValues[index].ateFood != 0, resultValues[index].done != 0};
  }
  return output;
}

void Batch::simulateSequence(std::span<const snake::game::Action> actions,
                             std::size_t stepCount) {
  impl_->RunSequence(actions, stepCount);
}

}  // namespace snake::training::metal
