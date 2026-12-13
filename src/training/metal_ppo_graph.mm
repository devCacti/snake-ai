#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "metal_ppo_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace snake::training::metal {
namespace {

constexpr std::size_t kGridElementsPerSample = 6U * 11U * 11U;
constexpr std::size_t kFeatureCount = 11U;
constexpr std::size_t kActionCount = 3U;
constexpr float kAdamBeta1 = 0.9F;
constexpr float kAdamBeta2 = 0.999F;
constexpr float kAdamEpsilon = 1.0e-8F;

using Shape = NSArray<NSNumber*>;

NSArray<NSNumber*>* MakeShape(const std::vector<std::int64_t>& dims) {
  NSMutableArray<NSNumber*>* shape =
      [NSMutableArray arrayWithCapacity:dims.size()];
  for (const std::int64_t dim : dims) {
    [shape addObject:@(dim)];
  }
  return shape;
}

NSArray<NSNumber*>* MakeShape(std::initializer_list<std::int64_t> dims) {
  return MakeShape(std::vector<std::int64_t>(dims));
}

MPSGraphTensor* Add(MPSGraph* graph, MPSGraphTensor* a, MPSGraphTensor* b,
                    NSString* name) {
  return [graph additionWithPrimaryTensor:a secondaryTensor:b name:name];
}

MPSGraphTensor* Mul(MPSGraph* graph, MPSGraphTensor* a, MPSGraphTensor* b,
                    NSString* name) {
  return [graph multiplicationWithPrimaryTensor:a secondaryTensor:b
                                           name:name];
}

MPSGraphTensor* MatMul(MPSGraph* graph, MPSGraphTensor* x, MPSGraphTensor* w,
                       NSString* name) {
  return [graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w
                                                  name:name];
}

std::vector<float> RandomWeights(std::size_t count, std::size_t fanIn,
                                 std::size_t fanOut, std::mt19937& random) {
  const float bound =
      std::sqrt(6.0F / static_cast<float>(fanIn + fanOut));
  std::uniform_real_distribution<float> distribution(-bound, bound);
  std::vector<float> values(count);
  std::generate(values.begin(), values.end(),
                [&] { return distribution(random); });
  return values;
}

std::vector<float> Zeros(std::size_t count) {
  return std::vector<float>(count, 0.0F);
}

}  // namespace

struct MetalPPOGraph::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  MPSGraph* graph = nil;
  PPOConfig config;
  std::uint64_t optimizerSteps = 0;
  std::uint64_t commandBufferContinuationCount = 0;

  MPSGraphTensor* gridInput = nil;
  MPSGraphTensor* featureInput = nil;
  MPSGraphTensor* maskInput = nil;
  MPSGraphTensor* actionInput = nil;
  MPSGraphTensor* oldLogProbabilityInput = nil;
  MPSGraphTensor* advantageInput = nil;
  MPSGraphTensor* returnInput = nil;
  MPSGraphTensor* policyValidInput = nil;
  MPSGraphTensor* sampleValidInput = nil;
  MPSGraphTensor* beta1PowerInput = nil;
  MPSGraphTensor* beta2PowerInput = nil;
  MPSGraphTensor* learningRateInput = nil;

  MPSGraphTensor* logits = nil;
  MPSGraphTensor* values = nil;
  MPSGraphTensor* totalLoss = nil;
  NSArray<MPSGraphOperation*>* updateOperations = nil;
  struct AsyncState {
    std::mutex mutex;
    std::string error;
  };
  std::shared_ptr<AsyncState> asyncState = std::make_shared<AsyncState>();
  std::vector<std::pair<id<MTLBuffer>, id<MTLBuffer>>>
      pendingOptimizerPowerBuffers;
  std::vector<id<MTLBuffer>> externalBuffers;

  struct Parameter {
    MPSGraphTensor* variable = nil;
    MPSGraphTensor* value = nil;
    MPSGraphTensor* momentumVariable = nil;
    MPSGraphTensor* momentum = nil;
    MPSGraphTensor* velocityVariable = nil;
    MPSGraphTensor* velocity = nil;
    MPSGraphTensor* importValue = nil;
    MPSGraphTensor* importMomentum = nil;
    MPSGraphTensor* importVelocity = nil;
    MPSGraphOperation* assignImportValue = nil;
    MPSGraphOperation* assignImportMomentum = nil;
    MPSGraphOperation* assignImportVelocity = nil;
    std::vector<std::int64_t> shape;
  };
  std::vector<Parameter> parameters;

  Impl(id<MTLDevice> metalDevice, id<MTLCommandQueue> commandQueue,
       const PPOConfig& requested)
      : device(metalDevice), queue(commandQueue), config(requested) {
    ValidateConfig();
    if (device == nil || queue == nil || queue.device != device) {
      throw std::invalid_argument("Metal device and its command queue are required");
    }
    graph = [MPSGraph new];
    BuildGraph();
  }

  void ValidateConfig() const {
    if (config.batchSize == 0 || config.batchSize > INT32_MAX ||
        config.convolutionWidth < 2 || config.convolutionWidth % 2 != 0 ||
        config.hiddenSize == 0 || config.hiddenSize > INT32_MAX ||
        !std::isfinite(config.learningRate) || config.learningRate <= 0.0F ||
        !std::isfinite(config.clipRange) || config.clipRange <= 0.0F ||
        !std::isfinite(config.valueCoefficient) ||
        config.valueCoefficient < 0.0F ||
        !std::isfinite(config.entropyCoefficient) ||
        config.entropyCoefficient < 0.0F) {
      throw std::invalid_argument("Invalid Metal PPO graph configuration");
    }
  }

  MPSGraphTensor* Placeholder(std::initializer_list<std::int64_t> dims,
                              NSString* name) {
    return [graph placeholderWithShape:MakeShape(dims)
                                  name:name];
  }

  MPSGraphTensor* Scalar(float value, NSString* name) {
    (void)name;
    return [graph constantWithScalar:value
                            dataType:MPSDataTypeFloat32];
  }

  Parameter MakeParameter(std::vector<std::int64_t> dims, std::size_t fanIn,
                          std::size_t fanOut, bool zero,
                          std::mt19937& random, NSString* name) {
    std::size_t count = 1;
    for (const std::int64_t dim : dims) {
      count *= static_cast<std::size_t>(dim);
    }
    std::vector<float> initial =
        zero ? Zeros(count) : RandomWeights(count, fanIn, fanOut, random);
    NSData* initialData =
        [NSData dataWithBytes:initial.data()
                       length:initial.size() * sizeof(float)];
    NSArray<NSNumber*>* shape = MakeShape(dims);

    Parameter parameter;
    parameter.shape = std::move(dims);
    parameter.variable =
        [graph variableWithData:initialData
                          shape:shape
                       dataType:MPSDataTypeFloat32
                           name:name];
    parameter.value = [graph readVariable:parameter.variable
                                     name:[name stringByAppendingString:@"Read"]];
    std::vector<float> zeroValues(count, 0.0F);
    NSData* zeros = [NSData dataWithBytes:zeroValues.data()
                                   length:zeroValues.size() * sizeof(float)];
    parameter.momentumVariable =
        [graph variableWithData:zeros
                          shape:shape
                       dataType:MPSDataTypeFloat32
                           name:[name stringByAppendingString:@"AdamM"]];
    parameter.momentum = [graph readVariable:parameter.momentumVariable
                                        name:[name stringByAppendingString:@"AdamMRead"]];
    parameter.velocityVariable =
        [graph variableWithData:zeros
                          shape:shape
                       dataType:MPSDataTypeFloat32
                           name:[name stringByAppendingString:@"AdamV"]];
    parameter.velocity = [graph readVariable:parameter.velocityVariable
                                        name:[name stringByAppendingString:@"AdamVRead"]];
    parameter.importValue =
        [graph placeholderWithShape:shape
                               name:[name stringByAppendingString:@"Import"]];
    parameter.importMomentum =
        [graph placeholderWithShape:shape
                               name:[name stringByAppendingString:@"ImportAdamM"]];
    parameter.importVelocity =
        [graph placeholderWithShape:shape
                               name:[name stringByAppendingString:@"ImportAdamV"]];
    parameter.assignImportValue =
        [graph assignVariable:parameter.variable
            withValueOfTensor:parameter.importValue
                         name:[name stringByAppendingString:@"ImportAssign"]];
    parameter.assignImportMomentum =
        [graph assignVariable:parameter.momentumVariable
            withValueOfTensor:parameter.importMomentum
                         name:[name stringByAppendingString:@"ImportAdamMAssign"]];
    parameter.assignImportVelocity =
        [graph assignVariable:parameter.velocityVariable
            withValueOfTensor:parameter.importVelocity
                         name:[name stringByAppendingString:@"ImportAdamVAssign"]];
    parameters.push_back(parameter);
    return parameter;
  }

  MPSGraphTensor* Conv(MPSGraphTensor* source, std::size_t inChannels,
                       std::size_t outChannels, std::mt19937& random,
                       NSString* name) {
    Parameter weights = MakeParameter(
        {static_cast<std::int64_t>(outChannels),
         static_cast<std::int64_t>(inChannels), 3, 3},
        inChannels * 9, outChannels * 9, false, random,
        [name stringByAppendingString:@"Weights"]);
    Parameter bias = MakeParameter(
        {1, static_cast<std::int64_t>(outChannels), 1, 1}, inChannels,
        outChannels, true, random, [name stringByAppendingString:@"Bias"]);
    MPSGraphConvolution2DOpDescriptor* descriptor =
        [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1
                           strideInY:1
                     dilationRateInX:1
                     dilationRateInY:1
                              groups:1
                         paddingLeft:1
                        paddingRight:1
                           paddingTop:1
                        paddingBottom:1
                        paddingStyle:MPSGraphPaddingStyleExplicit
                          dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                       weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraphTensor* convolved =
        [graph convolution2DWithSourceTensor:source
                               weightsTensor:weights.value
                                  descriptor:descriptor
                                        name:name];
    return [graph reLUWithTensor:Add(
                graph, convolved, bias.value,
                [name stringByAppendingString:@"BiasAdd"])
                             name:[name stringByAppendingString:@"Relu"]];
  }

  MPSGraphTensor* Dense(MPSGraphTensor* source, std::size_t inFeatures,
                       std::size_t outFeatures, std::mt19937& random,
                       NSString* name, bool relu) {
    Parameter weights = MakeParameter(
        {static_cast<std::int64_t>(inFeatures),
         static_cast<std::int64_t>(outFeatures)},
        inFeatures, outFeatures, false, random,
        [name stringByAppendingString:@"Weights"]);
    Parameter bias = MakeParameter(
        {1, static_cast<std::int64_t>(outFeatures)}, inFeatures, outFeatures,
        true, random, [name stringByAppendingString:@"Bias"]);
    MPSGraphTensor* output = Add(
        graph, MatMul(graph, source, weights.value,
                      [name stringByAppendingString:@"MatMul"]),
        bias.value, [name stringByAppendingString:@"BiasAdd"]);
    return relu ? [graph reLUWithTensor:output
                                   name:[name stringByAppendingString:@"Relu"]]
                : output;
  }

  void BuildGraph() {
    const std::int64_t batch = static_cast<std::int64_t>(config.batchSize);
    const std::size_t conv1 = config.convolutionWidth / 2;
    const std::size_t conv = config.convolutionWidth;
    const std::size_t hidden = config.hiddenSize;
    const std::size_t sharedInput = conv * 11U * 11U + kFeatureCount;
    gridInput = [graph placeholderWithShape:MakeShape({batch, 6, 11, 11})
                                   dataType:MPSDataTypeUInt8
                                       name:@"Grid"];
    featureInput = Placeholder({batch, 11}, @"Features");
    maskInput = [graph placeholderWithShape:MakeShape({batch, 3})
                                   dataType:MPSDataTypeUInt8
                                       name:@"ActionMasks"];
    actionInput = Placeholder({batch, 3}, @"ActionsOneHot");
    oldLogProbabilityInput = Placeholder({batch}, @"OldLogProbabilities");
    advantageInput = Placeholder({batch}, @"Advantages");
    returnInput = Placeholder({batch}, @"Returns");
    policyValidInput = Placeholder({batch}, @"PolicyValid");
    sampleValidInput = Placeholder({batch}, @"SampleValid");
    beta1PowerInput = Placeholder({}, @"AdamBeta1Power");
    beta2PowerInput = Placeholder({}, @"AdamBeta2Power");
    learningRateInput = Placeholder({}, @"LearningRate");

    std::mt19937 random(0x5A17U);
    MPSGraphTensor* gridFloat =
        [graph castTensor:gridInput toType:MPSDataTypeFloat32 name:@"GridFloat"];
    MPSGraphTensor* encoded = Conv(gridFloat, 6, conv1, random, @"Conv1");
    encoded = Conv(encoded, conv1, conv, random, @"Conv2");
    encoded = Conv(encoded, conv, conv, random, @"Conv3");
    encoded = [graph reshapeTensor:encoded
                         withShape:MakeShape({batch, static_cast<std::int64_t>(
                                                          conv * 11U * 11U)})
                              name:@"Flatten"];
    MPSGraphTensor* shared =
        [graph concatTensors:@[encoded, featureInput] dimension:1 name:@"JoinFeatures"];
    shared = Dense(shared, sharedInput, hidden, random, @"Shared", true);
    logits = Dense(shared, hidden, kActionCount, random, @"Policy", false);
    values = [graph reshapeTensor:Dense(shared, hidden, 1, random, @"Value", false)
                        withShape:MakeShape({batch})
                             name:@"ValueVector"];

    MPSGraphTensor* negative = Scalar(-1.0e9F, @"InvalidActionLogit");
    MPSGraphTensor* validLogits = Add(
        graph,
        Mul(graph, logits,
            [graph castTensor:maskInput
                       toType:MPSDataTypeFloat32
                         name:@"ActionMasksFloat"],
            @"MaskValidLogits"),
        Mul(graph,
            [graph subtractionWithPrimaryTensor:
                       [graph constantWithScalar:1.0
                                        dataType:MPSDataTypeFloat32]
                                      secondaryTensor:[graph castTensor:
                                                          maskInput
                                                                 toType:MPSDataTypeFloat32
                                                                   name:@"ActionMasksFloatForInvert"]
                                                 name:@"InvertMask"],
            negative, @"MaskInvalidLogits"),
        @"MaskedLogits");
    MPSGraphTensor* probabilities =
        [graph softMaxWithTensor:validLogits axis:1 name:@"PolicyProbabilities"];
    MPSGraphTensor* logProbabilities = [graph logarithmWithTensor:Add(
        graph, probabilities, Scalar(1.0e-8F, @"LogProbabilityEpsilon"),
        @"SafeProbabilities") name:@"PolicyLogProbabilities"];
    MPSGraphTensor* selectedLogProbability =
        [graph reductionSumWithTensor:Mul(graph, logProbabilities, actionInput,
                                          @"SelectedLogProbabilities")
                                  axis:1
                                  name:@"SelectedLogProbability"];
    MPSGraphTensor* ratio = [graph exponentWithTensor:
        [graph subtractionWithPrimaryTensor:selectedLogProbability
                           secondaryTensor:oldLogProbabilityInput
                                      name:@"LogProbabilityDifference"]
                                                 name:@"ProbabilityRatio"];
    MPSGraphTensor* clippedRatio = [graph minimumWithPrimaryTensor:
        [graph maximumWithPrimaryTensor:ratio
                       secondaryTensor:Scalar(1.0F - config.clipRange,
                                              @"LowerClip")
                                  name:@"RatioLowerBound"]
                         secondaryTensor:Scalar(1.0F + config.clipRange,
                                                @"UpperClip")
                                    name:@"ClippedRatio"];
    MPSGraphTensor* directSurrogate =
        Mul(graph, ratio, advantageInput, @"DirectSurrogate");
    MPSGraphTensor* clippedSurrogate =
        Mul(graph, clippedRatio, advantageInput, @"ClippedSurrogate");
    MPSGraphTensor* validPolicyRows =
        Mul(graph, policyValidInput, sampleValidInput, @"ValidPolicyRows");
    MPSGraphTensor* validCount =
        [graph reductionSumWithTensor:validPolicyRows
                                 axes:@[@0]
                                 name:@"ValidPolicyCount"];
    MPSGraphTensor* denominator =
        [graph maximumWithPrimaryTensor:validCount
                       secondaryTensor:Scalar(1.0F, @"MinimumValidCount")
                                  name:@"SafeValidPolicyCount"];
    MPSGraphTensor* clippedSurrogateMinimum =
        [graph minimumWithPrimaryTensor:directSurrogate
                       secondaryTensor:clippedSurrogate
                                  name:@"ClippedSurrogateMinimum"];
    MPSGraphTensor* maskedSurrogate =
        Mul(graph, clippedSurrogateMinimum, validPolicyRows,
            @"MaskedSurrogate");
    MPSGraphTensor* policyLoss = Mul(
        graph, Scalar(-1.0F, @"NegativePolicyScale"),
        Mul(graph,
            [graph reductionSumWithTensor:maskedSurrogate
                                     axes:@[@0]
                                     name:@"PolicySurrogateSum"],
            [graph reciprocalWithTensor:denominator
                                    name:@"PolicyNormalization"],
            @"NormalizedSurrogate"),
        @"PolicyLoss");

    MPSGraphTensor* valueDifference =
        [graph subtractionWithPrimaryTensor:values
                           secondaryTensor:returnInput
                                      name:@"ValueDifference"];
    MPSGraphTensor* valueSquared =
        Mul(graph, valueDifference, valueDifference, @"ValueSquared");
    MPSGraphTensor* sampleCount =
        [graph reductionSumWithTensor:sampleValidInput
                                 axes:@[@0]
                                 name:@"ValidSampleCount"];
    MPSGraphTensor* safeSampleCount =
        [graph maximumWithPrimaryTensor:sampleCount
                       secondaryTensor:Scalar(1.0F, @"MinimumValidSampleCount")
                                  name:@"SafeValidSampleCount"];
    MPSGraphTensor* maskedValueSquared =
        Mul(graph, valueSquared, sampleValidInput, @"MaskedValueSquared");
    MPSGraphTensor* valueLoss =
        Mul(graph,
            Mul(graph,
                [graph reductionSumWithTensor:maskedValueSquared
                                         axes:@[@0]
                                         name:@"ValueLossSum"],
                [graph reciprocalWithTensor:safeSampleCount
                                        name:@"ValueLossNormalization"],
                @"NormalizedValueLoss"),
            Scalar(config.valueCoefficient, @"ValueCoefficient"),
            @"WeightedValueLoss");
    MPSGraphTensor* entropyElements = Mul(
        graph, probabilities, logProbabilities, @"EntropyElements");
    MPSGraphTensor* entropyPerSample =
        [graph reductionSumWithTensor:entropyElements
                                 axis:1
                                 name:@"EntropyPerSample"];
    MPSGraphTensor* validEntropy =
        Mul(graph, entropyPerSample, validPolicyRows, @"ValidEntropy");
    MPSGraphTensor* entropy = Mul(
        graph, Scalar(-1.0F, @"NegativeEntropy"),
        Mul(graph,
            [graph reductionSumWithTensor:validEntropy
                                     axes:@[@0]
                                     name:@"EntropySum"],
            [graph reciprocalWithTensor:denominator
                                    name:@"EntropyNormalization"],
            @"NormalizedEntropy"),
        @"PolicyEntropy");
    MPSGraphTensor* entropyLoss =
        Mul(graph, entropy, Scalar(-config.entropyCoefficient,
                                   @"NegativeEntropyCoefficient"),
            @"EntropyLoss");
    totalLoss = Add(graph, Add(graph, policyLoss, valueLoss, @"PolicyValueLoss"),
                    entropyLoss, @"PPOLoss");

    NSMutableArray<MPSGraphTensor*>* differentiableParameters =
        [NSMutableArray arrayWithCapacity:parameters.size()];
    for (const Parameter& parameter : parameters) {
      [differentiableParameters addObject:parameter.value];
    }
    NSDictionary<MPSGraphTensor*, MPSGraphTensor*>* gradients =
        [graph gradientForPrimaryTensor:totalLoss
                             withTensors:differentiableParameters
                                    name:@"PPOGradients"];
    MPSGraphTensor* beta1 = Scalar(kAdamBeta1, @"AdamBeta1");
    MPSGraphTensor* beta2 = Scalar(kAdamBeta2, @"AdamBeta2");
    MPSGraphTensor* epsilon = Scalar(kAdamEpsilon, @"AdamEpsilon");
    NSMutableArray<MPSGraphOperation*>* assignments =
        [NSMutableArray arrayWithCapacity:parameters.size() * 3U];
    for (Parameter& parameter : parameters) {
      NSArray<MPSGraphTensor*>* updates =
          [graph adamWithLearningRateTensor:learningRateInput
                                beta1Tensor:beta1
                                beta2Tensor:beta2
                              epsilonTensor:epsilon
                           beta1PowerTensor:beta1PowerInput
                           beta2PowerTensor:beta2PowerInput
                               valuesTensor:parameter.value
                             momentumTensor:parameter.momentum
                              velocityTensor:parameter.velocity
                       maximumVelocityTensor:nil
                              gradientTensor:gradients[parameter.value]
                                        name:@"AdamUpdate"];
      if (updates.count != 3) {
        throw std::runtime_error("MPSGraph returned an unexpected Adam update");
      }
      [assignments addObject:[graph assignVariable:parameter.variable
                                  withValueOfTensor:updates[0]
                                               name:@"AssignParameter"]];
      [assignments addObject:[graph assignVariable:parameter.momentumVariable
                                  withValueOfTensor:updates[1]
                                               name:@"AssignAdamMomentum"]];
      [assignments addObject:[graph assignVariable:parameter.velocityVariable
                                  withValueOfTensor:updates[2]
                                               name:@"AssignAdamVelocity"]];
    }
    updateOperations = assignments;
  }

  id<MTLBuffer> Buffer(void* pointer, std::size_t minimumBytes,
                       const char* label) const {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)pointer;
    if (buffer == nil || buffer.length < minimumBytes || buffer.device != device) {
      throw std::invalid_argument(std::string("Invalid or undersized Metal buffer: ") +
                                  label);
    }
    return buffer;
  }

  MPSGraphTensorData* TensorData(id<MTLBuffer> buffer,
                                std::initializer_list<std::int64_t> dims) const {
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer
                                                   shape:MakeShape(dims)
                                                dataType:MPSDataTypeFloat32];
  }

  NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* Feeds(
      const PPOBuffers& buffers, bool training) const {
    const std::size_t batch = config.batchSize;
    NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds =
        [NSMutableDictionary dictionary];
    id<MTLBuffer> grid = Buffer(buffers.grid,
                                batch * kGridElementsPerSample * sizeof(std::uint8_t),
                                "grid");
    id<MTLBuffer> features =
        Buffer(buffers.features, batch * kFeatureCount * sizeof(float),
               "features");
    feeds[gridInput] = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:grid
                    shape:MakeShape({static_cast<std::int64_t>(batch), 6, 11, 11})
                 dataType:MPSDataTypeUInt8];
    feeds[featureInput] =
        TensorData(features, {static_cast<std::int64_t>(batch), 11});
    if (training) {
      feeds[maskInput] = [[MPSGraphTensorData alloc]
          initWithMTLBuffer:Buffer(buffers.actionMasks,
                                   batch * kActionCount * sizeof(std::uint8_t),
                                   "action masks")
                      shape:MakeShape({static_cast<std::int64_t>(batch), 3})
                   dataType:MPSDataTypeUInt8];
      feeds[actionInput] = TensorData(
          Buffer(buffers.actionOneHot, batch * kActionCount * sizeof(float),
                 "action one-hot"),
          {static_cast<std::int64_t>(batch), 3});
      feeds[oldLogProbabilityInput] = TensorData(
          Buffer(buffers.oldLogProbabilities, batch * sizeof(float),
                 "old log probabilities"),
          {static_cast<std::int64_t>(batch)});
      feeds[advantageInput] = TensorData(
          Buffer(buffers.advantages, batch * sizeof(float), "advantages"),
          {static_cast<std::int64_t>(batch)});
      feeds[returnInput] = TensorData(
          Buffer(buffers.returns, batch * sizeof(float), "returns"),
          {static_cast<std::int64_t>(batch)});
      feeds[policyValidInput] = TensorData(
          Buffer(buffers.policyValid, batch * sizeof(float), "policy valid"),
          {static_cast<std::int64_t>(batch)});
      feeds[sampleValidInput] = TensorData(
          Buffer(buffers.sampleValid, batch * sizeof(float), "sample valid"),
          {static_cast<std::int64_t>(batch)});
      feeds[learningRateInput] =
          TensorData(Buffer(buffers.learningRate, sizeof(float), "learning rate"),
                     {});
    }
    return feeds;
  }

  MPSGraphTensorDataDictionary* Results(const PPOBuffers& buffers,
                                        bool training) const {
    const std::size_t batch = config.batchSize;
    NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* results =
        [NSMutableDictionary dictionary];
    results[logits] = TensorData(
        Buffer(buffers.logits, batch * kActionCount * sizeof(float), "logits"),
        {static_cast<std::int64_t>(batch), 3});
    results[values] = TensorData(
        Buffer(buffers.values, batch * sizeof(float), "values"),
        {static_cast<std::int64_t>(batch)});
    if (training) {
      results[totalLoss] = TensorData(
          Buffer(buffers.loss, sizeof(float), "loss"), {});
    }
    return results;
  }

  void Enqueue(NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds,
               MPSGraphTensorDataDictionary* results,
               NSArray<MPSGraphOperation*>* operations) {
    MPSGraphExecutionDescriptor* descriptor =
        [MPSGraphExecutionDescriptor new];
    descriptor.waitUntilCompleted = NO;
    const std::shared_ptr<AsyncState> state = asyncState;
    descriptor.completionHandler =
        ^(MPSGraphTensorDataDictionary*,
          NSError* error) {
          if (error == nil) {
            return;
          }
          std::lock_guard lock(state->mutex);
          state->error = error.localizedDescription.UTF8String;
        };
    [graph runAsyncWithMTLCommandQueue:queue
                                 feeds:feeds
                      targetOperations:operations
                     resultsDictionary:results
                   executionDescriptor:descriptor];
  }

  void Infer(const PPOBuffers& buffers, void* commandBufferPointer) {
    @autoreleasepool {
      if (commandBufferPointer == nullptr) {
        Enqueue(Feeds(buffers, false), Results(buffers, false), nil);
        return;
      }
      MPSCommandBuffer* commandBuffer =
          (__bridge MPSCommandBuffer*)commandBufferPointer;
      if (commandBuffer.commandQueue != queue) {
        throw std::invalid_argument(
            "MPSGraph command buffer must use the graph command queue");
      }
      MPSGraphExecutionDescriptor* descriptor =
          [MPSGraphExecutionDescriptor new];
      descriptor.waitUntilCompleted = NO;
      const std::shared_ptr<AsyncState> state = asyncState;
      descriptor.completionHandler =
          ^(MPSGraphTensorDataDictionary*,
            NSError* error) {
            if (error == nil) {
              return;
            }
            std::lock_guard lock(state->mutex);
            state->error = error.localizedDescription.UTF8String;
          };
      id<MTLCommandBuffer> rootBefore = commandBuffer.rootCommandBuffer;
      [graph encodeToCommandBuffer:commandBuffer
                             feeds:Feeds(buffers, false)
                  targetOperations:nil
                 resultsDictionary:Results(buffers, false)
               executionDescriptor:descriptor];
      if (commandBuffer.rootCommandBuffer != rootBefore) {
        ++commandBufferContinuationCount;
      }
    }
  }

  void TrainStep(const PPOBuffers& buffers, void* commandBufferPointer) {
    @autoreleasepool {
      ++optimizerSteps;
      id<MTLBuffer> stepBeta1Power =
          [device newBufferWithLength:sizeof(float)
                              options:MTLResourceStorageModeShared];
      id<MTLBuffer> stepBeta2Power =
          [device newBufferWithLength:sizeof(float)
                              options:MTLResourceStorageModeShared];
      if (stepBeta1Power == nil || stepBeta2Power == nil) {
        throw std::runtime_error(
            "Unable to allocate Metal Adam step buffers");
      }
      *static_cast<float*>(stepBeta1Power.contents) =
          static_cast<float>(std::pow(kAdamBeta1, optimizerSteps));
      *static_cast<float*>(stepBeta2Power.contents) =
          static_cast<float>(std::pow(kAdamBeta2, optimizerSteps));
      NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds =
          Feeds(buffers, true);
      feeds[beta1PowerInput] = TensorData(stepBeta1Power, {});
      feeds[beta2PowerInput] = TensorData(stepBeta2Power, {});
      pendingOptimizerPowerBuffers.emplace_back(stepBeta1Power,
                                                stepBeta2Power);
      MPSGraphTensorDataDictionary* results = Results(buffers, true);
      if (commandBufferPointer == nullptr) {
        Enqueue(feeds, results, updateOperations);
        return;
      }
      MPSCommandBuffer* commandBuffer =
          (__bridge MPSCommandBuffer*)commandBufferPointer;
      if (commandBuffer.commandQueue != queue) {
        throw std::invalid_argument(
            "MPSGraph command buffer must use the graph command queue");
      }
      MPSGraphExecutionDescriptor* descriptor =
          [MPSGraphExecutionDescriptor new];
      descriptor.waitUntilCompleted = NO;
      const std::shared_ptr<AsyncState> state = asyncState;
      descriptor.completionHandler =
          ^(MPSGraphTensorDataDictionary*,
            NSError* error) {
            if (error == nil) {
              return;
            }
            std::lock_guard lock(state->mutex);
            state->error = error.localizedDescription.UTF8String;
          };
      id<MTLCommandBuffer> rootBefore = commandBuffer.rootCommandBuffer;
      [graph encodeToCommandBuffer:commandBuffer
                             feeds:feeds
                  targetOperations:updateOperations
                 resultsDictionary:results
               executionDescriptor:descriptor];
      if (commandBuffer.rootCommandBuffer != rootBefore) {
        ++commandBufferContinuationCount;
      }
    }
  }

  void Synchronize(void* commandBufferPointer = nullptr) {
    id<MTLCommandBuffer> commandBuffer = nil;
    if (commandBufferPointer == nullptr) {
      commandBuffer = [queue commandBuffer];
    } else {
      MPSCommandBuffer* sharedCommandBuffer =
          (__bridge MPSCommandBuffer*)commandBufferPointer;
      if (sharedCommandBuffer.commandQueue != queue) {
        throw std::invalid_argument(
            "MPSGraph command buffer must use the graph command queue");
      }
      commandBuffer = sharedCommandBuffer.rootCommandBuffer;
    }
    if (commandBuffer == nil) {
      throw std::runtime_error(
          "Could not create MPSGraph synchronization command buffer");
    }
    if (commandBufferPointer == nullptr) {
      [commandBuffer commit];
    }
    [commandBuffer waitUntilCompleted];
    if (commandBuffer.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error("MPSGraph synchronization failed");
    }
    pendingOptimizerPowerBuffers.clear();
    std::lock_guard lock(asyncState->mutex);
    if (!asyncState->error.empty()) {
      const std::string message = std::move(asyncState->error);
      asyncState->error.clear();
      throw std::runtime_error("MPSGraph execution failed: " + message);
    }
  }

  void* AllocateSharedBuffer(std::size_t byteCount) {
    if (byteCount == 0) {
      throw std::invalid_argument("Metal buffer size must be positive");
    }
    id<MTLBuffer> buffer =
        [device newBufferWithLength:byteCount
                            options:MTLResourceStorageModeShared];
    if (buffer == nil) {
      throw std::runtime_error("Could not allocate a Metal graph buffer");
    }
    externalBuffers.push_back(buffer);
    return (__bridge void*)buffer;
  }

  std::size_t ParameterElementCount(const Parameter& parameter) const {
    std::size_t count = 1;
    for (const std::int64_t dim : parameter.shape) {
      count *= static_cast<std::size_t>(dim);
    }
    return count;
  }

  void SaveCheckpoint(const std::filesystem::path& path) {
    Synchronize();
    @autoreleasepool {
      NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* results =
          [NSMutableDictionary dictionary];
      std::vector<id<MTLBuffer>> valueBuffers;
      std::vector<id<MTLBuffer>> momentumBuffers;
      std::vector<id<MTLBuffer>> velocityBuffers;
      valueBuffers.reserve(parameters.size());
      momentumBuffers.reserve(parameters.size());
      velocityBuffers.reserve(parameters.size());
      for (const Parameter& parameter : parameters) {
        const std::size_t bytes =
            ParameterElementCount(parameter) * sizeof(float);
        id<MTLBuffer> value = [device newBufferWithLength:bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> momentum = [device newBufferWithLength:bytes
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> velocity = [device newBufferWithLength:bytes
                                                     options:MTLResourceStorageModeShared];
        if (value == nil || momentum == nil || velocity == nil) {
          throw std::runtime_error("Could not allocate checkpoint buffers");
        }
        NSArray<NSNumber*>* shape = MakeShape(parameter.shape);
        results[parameter.value] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:value shape:shape dataType:MPSDataTypeFloat32];
        results[parameter.momentum] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:momentum shape:shape dataType:MPSDataTypeFloat32];
        results[parameter.velocity] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:velocity shape:shape dataType:MPSDataTypeFloat32];
        valueBuffers.push_back(value);
        momentumBuffers.push_back(momentum);
        velocityBuffers.push_back(velocity);
      }
      [graph runWithMTLCommandQueue:queue
                              feeds:@{}
                   targetOperations:nil
                  resultsDictionary:results];

      const std::filesystem::path temporary = path.string() + ".tmp";
      std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
      if (!output) {
        throw std::runtime_error("Could not create Metal checkpoint");
      }
      constexpr char magic[8] = {'S', 'N', 'K', 'M', 'T', 'L', '0', '1'};
      const std::uint32_t version = 1;
      const std::uint64_t batchSize = config.batchSize;
      const std::uint64_t convolutionWidth = config.convolutionWidth;
      const std::uint64_t hiddenSize = config.hiddenSize;
      const float learningRate = config.learningRate;
      const float clipRange = config.clipRange;
      const float valueCoefficient = config.valueCoefficient;
      const float entropyCoefficient = config.entropyCoefficient;
      const std::uint64_t optimizerStepsValue = optimizerSteps;
      const std::uint64_t parameterCount = parameters.size();
      output.write(magic, sizeof(magic));
      output.write(reinterpret_cast<const char*>(&version), sizeof(version));
      output.write(reinterpret_cast<const char*>(&batchSize), sizeof(batchSize));
      output.write(reinterpret_cast<const char*>(&convolutionWidth),
                   sizeof(convolutionWidth));
      output.write(reinterpret_cast<const char*>(&hiddenSize), sizeof(hiddenSize));
      output.write(reinterpret_cast<const char*>(&learningRate),
                   sizeof(learningRate));
      output.write(reinterpret_cast<const char*>(&clipRange), sizeof(clipRange));
      output.write(reinterpret_cast<const char*>(&valueCoefficient),
                   sizeof(valueCoefficient));
      output.write(reinterpret_cast<const char*>(&entropyCoefficient),
                   sizeof(entropyCoefficient));
      output.write(reinterpret_cast<const char*>(&optimizerStepsValue),
                   sizeof(optimizerStepsValue));
      output.write(reinterpret_cast<const char*>(&parameterCount),
                   sizeof(parameterCount));
      for (std::size_t index = 0; index < parameters.size(); ++index) {
        const std::uint64_t elementCount =
            ParameterElementCount(parameters[index]);
        output.write(reinterpret_cast<const char*>(&elementCount),
                     sizeof(elementCount));
        const std::size_t bytes =
            static_cast<std::size_t>(elementCount) * sizeof(float);
        output.write(static_cast<const char*>(valueBuffers[index].contents),
                     static_cast<std::streamsize>(bytes));
        output.write(
            static_cast<const char*>(momentumBuffers[index].contents),
            static_cast<std::streamsize>(bytes));
        output.write(static_cast<const char*>(velocityBuffers[index].contents),
                     static_cast<std::streamsize>(bytes));
      }
      output.flush();
      if (!output) {
        throw std::runtime_error("Could not write Metal checkpoint");
      }
      output.close();
      std::error_code error;
      std::filesystem::rename(temporary, path, error);
      if (error) {
        throw std::filesystem::filesystem_error(
            "Could not publish Metal checkpoint", temporary, path, error);
      }
    }
  }

  void LoadCheckpoint(const std::filesystem::path& path) {
    Synchronize();
    std::ifstream input(path, std::ios::binary);
    if (!input) {
      throw std::runtime_error("Could not open Metal checkpoint");
    }
    char magic[8]{};
    std::uint32_t version = 0;
    std::uint64_t batchSize = 0;
    std::uint64_t convolutionWidth = 0;
    std::uint64_t hiddenSize = 0;
    float learningRate = 0.0F;
    float clipRange = 0.0F;
    float valueCoefficient = 0.0F;
    float entropyCoefficient = 0.0F;
    std::uint64_t loadedOptimizerSteps = 0;
    std::uint64_t parameterCount = 0;
    input.read(magic, sizeof(magic));
    input.read(reinterpret_cast<char*>(&version), sizeof(version));
    input.read(reinterpret_cast<char*>(&batchSize), sizeof(batchSize));
    input.read(reinterpret_cast<char*>(&convolutionWidth),
               sizeof(convolutionWidth));
    input.read(reinterpret_cast<char*>(&hiddenSize), sizeof(hiddenSize));
    input.read(reinterpret_cast<char*>(&learningRate), sizeof(learningRate));
    input.read(reinterpret_cast<char*>(&clipRange), sizeof(clipRange));
    input.read(reinterpret_cast<char*>(&valueCoefficient),
               sizeof(valueCoefficient));
    input.read(reinterpret_cast<char*>(&entropyCoefficient),
               sizeof(entropyCoefficient));
    input.read(reinterpret_cast<char*>(&loadedOptimizerSteps),
               sizeof(loadedOptimizerSteps));
    input.read(reinterpret_cast<char*>(&parameterCount), sizeof(parameterCount));
    constexpr char expectedMagic[8] = {'S', 'N', 'K', 'M', 'T', 'L', '0', '1'};
    if (!input || std::memcmp(magic, expectedMagic, sizeof(magic)) != 0 ||
        version != 1 || batchSize == 0 ||
        convolutionWidth != config.convolutionWidth ||
        hiddenSize != config.hiddenSize || !std::isfinite(learningRate) ||
        !std::isfinite(clipRange) || !std::isfinite(valueCoefficient) ||
        !std::isfinite(entropyCoefficient) ||
        parameterCount != parameters.size()) {
      throw std::runtime_error(
          "Metal checkpoint format or network dimensions are unsupported");
    }

    NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds =
        [NSMutableDictionary dictionary];
    NSMutableArray<MPSGraphOperation*>* assignments =
        [NSMutableArray arrayWithCapacity:parameters.size() * 3U];
    std::vector<id<MTLBuffer>> parameterBuffers;
    parameterBuffers.reserve(parameters.size() * 3U);
    for (const Parameter& parameter : parameters) {
      std::uint64_t elementCount = 0;
      input.read(reinterpret_cast<char*>(&elementCount), sizeof(elementCount));
      if (!input || elementCount != ParameterElementCount(parameter)) {
        throw std::runtime_error(
            "Metal checkpoint parameter shape does not match the model");
      }
      const std::size_t bytes =
          static_cast<std::size_t>(elementCount) * sizeof(float);
      id<MTLBuffer> value = [device newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared];
      id<MTLBuffer> momentum = [device newBufferWithLength:bytes
                                                   options:MTLResourceStorageModeShared];
      id<MTLBuffer> velocity = [device newBufferWithLength:bytes
                                                   options:MTLResourceStorageModeShared];
      if (value == nil || momentum == nil || velocity == nil) {
        throw std::runtime_error("Could not allocate Metal checkpoint buffers");
      }
      input.read(static_cast<char*>(value.contents),
                 static_cast<std::streamsize>(bytes));
      input.read(static_cast<char*>(momentum.contents),
                 static_cast<std::streamsize>(bytes));
      input.read(static_cast<char*>(velocity.contents),
                 static_cast<std::streamsize>(bytes));
      if (!input) {
        throw std::runtime_error("Metal checkpoint ended before its parameters");
      }
      NSArray<NSNumber*>* shape = MakeShape(parameter.shape);
      feeds[parameter.importValue] = [[MPSGraphTensorData alloc]
          initWithMTLBuffer:value shape:shape dataType:MPSDataTypeFloat32];
      feeds[parameter.importMomentum] = [[MPSGraphTensorData alloc]
          initWithMTLBuffer:momentum shape:shape dataType:MPSDataTypeFloat32];
      feeds[parameter.importVelocity] = [[MPSGraphTensorData alloc]
          initWithMTLBuffer:velocity shape:shape dataType:MPSDataTypeFloat32];
      [assignments addObject:parameter.assignImportValue];
      [assignments addObject:parameter.assignImportMomentum];
      [assignments addObject:parameter.assignImportVelocity];
      parameterBuffers.push_back(value);
      parameterBuffers.push_back(momentum);
      parameterBuffers.push_back(velocity);
    }
    if (input.peek() != std::char_traits<char>::eof()) {
      throw std::runtime_error("Metal checkpoint has unexpected trailing data");
    }
    [graph runWithMTLCommandQueue:queue
                            feeds:feeds
                 targetOperations:assignments
                resultsDictionary:@{}];
    optimizerSteps = loadedOptimizerSteps;
  }

  void CopyStateTo(Impl& target) {
    if (device != target.device || config.convolutionWidth !=
                                      target.config.convolutionWidth ||
        config.hiddenSize != target.config.hiddenSize ||
        config.learningRate != target.config.learningRate ||
        config.clipRange != target.config.clipRange ||
        config.valueCoefficient != target.config.valueCoefficient ||
        config.entropyCoefficient != target.config.entropyCoefficient ||
        parameters.size() != target.parameters.size()) {
      throw std::invalid_argument(
          "Metal PPO graphs must share a device and model architecture");
    }
    Synchronize();
    target.Synchronize();
    @autoreleasepool {
      NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* results =
          [NSMutableDictionary dictionary];
      NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds =
          [NSMutableDictionary dictionary];
      NSMutableArray<MPSGraphOperation*>* assignments =
          [NSMutableArray arrayWithCapacity:parameters.size() * 3U];
      std::vector<id<MTLBuffer>> parameterBuffers;
      parameterBuffers.reserve(parameters.size() * 3U);
      for (std::size_t index = 0; index < parameters.size(); ++index) {
        const Parameter& source = parameters[index];
        const Parameter& destination = target.parameters[index];
        if (source.shape != destination.shape) {
          throw std::invalid_argument(
              "Metal PPO graphs have incompatible parameter shapes");
        }
        const std::size_t bytes =
            ParameterElementCount(source) * sizeof(float);
        id<MTLBuffer> value = [device newBufferWithLength:bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> momentum = [device newBufferWithLength:bytes
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> velocity = [device newBufferWithLength:bytes
                                                     options:MTLResourceStorageModeShared];
        if (value == nil || momentum == nil || velocity == nil) {
          throw std::runtime_error("Could not allocate Metal PPO state buffers");
        }
        NSArray<NSNumber*>* shape = MakeShape(source.shape);
        results[source.value] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:value shape:shape dataType:MPSDataTypeFloat32];
        results[source.momentum] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:momentum shape:shape dataType:MPSDataTypeFloat32];
        results[source.velocity] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:velocity shape:shape dataType:MPSDataTypeFloat32];
        feeds[destination.importValue] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:value shape:shape dataType:MPSDataTypeFloat32];
        feeds[destination.importMomentum] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:momentum shape:shape dataType:MPSDataTypeFloat32];
        feeds[destination.importVelocity] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:velocity shape:shape dataType:MPSDataTypeFloat32];
        [assignments addObject:destination.assignImportValue];
        [assignments addObject:destination.assignImportMomentum];
        [assignments addObject:destination.assignImportVelocity];
        parameterBuffers.push_back(value);
        parameterBuffers.push_back(momentum);
        parameterBuffers.push_back(velocity);
      }
      [graph runWithMTLCommandQueue:queue
                              feeds:@{}
                   targetOperations:nil
                  resultsDictionary:results];
      [target.graph runWithMTLCommandQueue:target.queue
                                     feeds:feeds
                          targetOperations:assignments
                         resultsDictionary:@{}];
      target.optimizerSteps = optimizerSteps;
    }
  }
};

MetalPPOGraph::MetalPPOGraph(void* metalDevice, void* commandQueue,
                             const PPOConfig& config)
    : impl_(std::make_unique<Impl>(
          (__bridge id<MTLDevice>)metalDevice,
          (__bridge id<MTLCommandQueue>)commandQueue, config)) {}

MetalPPOGraph::~MetalPPOGraph() = default;
MetalPPOGraph::MetalPPOGraph(MetalPPOGraph&&) noexcept = default;
MetalPPOGraph& MetalPPOGraph::operator=(MetalPPOGraph&&) noexcept = default;

std::size_t MetalPPOGraph::batchSize() const noexcept {
  return impl_ ? impl_->config.batchSize : 0U;
}

std::uint64_t MetalPPOGraph::commandBufferContinuationCount() const noexcept {
  return impl_ ? impl_->commandBufferContinuationCount : 0U;
}

void* MetalPPOGraph::allocateSharedBuffer(std::size_t byteCount) {
  if (!impl_) {
    throw std::logic_error("Metal PPO graph has been moved from");
  }
  return impl_->AllocateSharedBuffer(byteCount);
}

void MetalPPOGraph::infer(const PPOBuffers& buffers, void* commandBuffer) {
  if (!impl_) {
    throw std::logic_error("Metal PPO graph has been moved from");
  }
  impl_->Infer(buffers, commandBuffer);
}

void MetalPPOGraph::trainStep(const PPOBuffers& buffers,
                              void* commandBuffer) {
  if (!impl_) {
    throw std::logic_error("Metal PPO graph has been moved from");
  }
  impl_->TrainStep(buffers, commandBuffer);
}

void MetalPPOGraph::synchronize(void* commandBuffer) {
  if (!impl_) {
    throw std::logic_error("Metal PPO graph has been moved from");
  }
  impl_->Synchronize(commandBuffer);
}

void MetalPPOGraph::saveCheckpoint(const std::filesystem::path& path) {
  if (!impl_) {
    throw std::logic_error("Metal PPO graph has been moved from");
  }
  impl_->SaveCheckpoint(path);
}

void MetalPPOGraph::loadCheckpoint(const std::filesystem::path& path) {
  if (!impl_) {
    throw std::logic_error("Metal PPO graph has been moved from");
  }
  impl_->LoadCheckpoint(path);
}

void MetalPPOGraph::copyStateTo(MetalPPOGraph& target) {
  if (!impl_ || !target.impl_) {
    throw std::logic_error("Metal PPO graph has been moved from");
  }
  impl_->CopyStateTo(*target.impl_);
}

}  // namespace snake::training::metal
