#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      std::cout << "No Metal device; command batch smoke test skipped\n";
      return 0;
    }

    try {
      constexpr char source[] = R"metal(
#include <metal_stdlib>
using namespace metal;

kernel void run_steps(device float* value [[buffer(0)]],
                      uint index [[thread_position_in_grid]]) {
  if (index != 0) {
    return;
  }
  for (uint step = 0; step < 128; ++step) {
    value[0] += 1.0f;
  }
}

kernel void add_after_loop(device float* value [[buffer(0)]],
                           uint index [[thread_position_in_grid]]) {
  if (index == 0) {
    value[0] += 7.0f;
  }
}
)metal";
      NSError* error = nil;
      id<MTLLibrary> library =
          [device newLibraryWithSource:@(source) options:nil error:&error];
      Require(library != nil,
              error == nil ? "Could not compile Metal command test kernels"
                           : error.localizedDescription.UTF8String);
      id<MTLFunction> runStepsFunction =
          [library newFunctionWithName:@"run_steps"];
      id<MTLFunction> addFunction =
          [library newFunctionWithName:@"add_after_loop"];
      id<MTLComputePipelineState> runStepsPipeline =
          [device newComputePipelineStateWithFunction:runStepsFunction
                                                 error:&error];
      Require(runStepsPipeline != nil,
              error == nil ? "Could not create loop pipeline"
                           : error.localizedDescription.UTF8String);
      id<MTLComputePipelineState> addPipeline =
          [device newComputePipelineStateWithFunction:addFunction
                                                 error:&error];
      Require(addPipeline != nil,
              error == nil ? "Could not create dependent pipeline"
                           : error.localizedDescription.UTF8String);

      id<MTLBuffer> value =
          [device newBufferWithLength:sizeof(float)
                              options:MTLResourceStorageModeShared];
      Require(value != nil, "Could not allocate command output");
      *static_cast<float*>(value.contents) = 0.0F;
      id<MTLBuffer> input =
          [device newBufferWithLength:sizeof(float)
                              options:MTLResourceStorageModeShared];
      Require(input != nil, "Could not allocate graph input");
      *static_cast<float*>(input.contents) = 3.0F;

      id<MTLCommandQueue> queue = [device newCommandQueue];
      id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
      MPSCommandBuffer* mpsCommandBuffer =
          [MPSCommandBuffer commandBufferWithCommandBuffer:commandBuffer];
      MPSGraph* graph = [MPSGraph new];
      MPSGraphTensor* graphInput =
          [graph placeholderWithShape:@[@1]
                              dataType:MPSDataTypeFloat32
                                  name:@"Input"];
      MPSGraphTensor* graphOutput = [graph
          additionWithPrimaryTensor:graphInput
                    secondaryTensor:[graph constantWithScalar:5.0F
                                                      dataType:MPSDataTypeFloat32]
                               name:@"AddFive"];
      MPSGraphTensorDataDictionary* feeds = @{
        graphInput : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:input
                        shape:@[@1]
                     dataType:MPSDataTypeFloat32]
      };
      MPSGraphTensorDataDictionary* results = @{
        graphOutput : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:value
                        shape:@[@1]
                     dataType:MPSDataTypeFloat32]
      };
      [graph encodeToCommandBuffer:mpsCommandBuffer
                             feeds:feeds
                  targetOperations:nil
                 resultsDictionary:results
               executionDescriptor:nil];
      const bool graphCommittedAndContinued =
          mpsCommandBuffer.rootCommandBuffer != commandBuffer;
      id<MTLComputeCommandEncoder> loopEncoder =
          [mpsCommandBuffer computeCommandEncoder];
      Require(loopEncoder != nil, "Could not create loop command encoder");
      [loopEncoder setComputePipelineState:runStepsPipeline];
      [loopEncoder setBuffer:value offset:0 atIndex:0];
      [loopEncoder dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [loopEncoder endEncoding];

      id<MTLComputeCommandEncoder> dependentEncoder =
          [mpsCommandBuffer computeCommandEncoder];
      Require(dependentEncoder != nil,
              "Could not create dependent command encoder");
      [dependentEncoder setComputePipelineState:addPipeline];
      [dependentEncoder setBuffer:value offset:0 atIndex:0];
      [dependentEncoder dispatchThreads:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [dependentEncoder endEncoding];
      [mpsCommandBuffer commit];
      id<MTLCommandBuffer> finalCommandBuffer =
          mpsCommandBuffer.rootCommandBuffer;
      [finalCommandBuffer waitUntilCompleted];
      Require(finalCommandBuffer.status == MTLCommandBufferStatusCompleted,
              finalCommandBuffer.error == nil
                  ? "Metal command sequence did not complete"
                  : finalCommandBuffer.error.localizedDescription.UTF8String);
      Require(*static_cast<const float*>(value.contents) == 143.0F,
              "GPU loop and dependent command produced an unexpected result");
      std::cout << "MPSGraph committed and continued during encode: "
                << (graphCommittedAndContinued ? "yes" : "no") << '\n';
    } catch (const std::exception& exception) {
      std::cerr << "Metal command batch smoke test failed: "
                << exception.what() << '\n';
      return 1;
    }
    std::cout << "Metal command batch smoke test passed\n";
  }
  return 0;
}
