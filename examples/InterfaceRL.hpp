#ifndef INTERFACERL_HPP
#define INTERFACERL_HPP

#include "../interface/InterfaceBase.hpp"

#include "../../memlp/MLP.h"
#include "../../memlp/ReplayMemory.hpp"
#include "../../memlp/OrnsteinUhlenbeckNoise.h"
#include <memory>
#include "../utils/sharedMem.hpp"

#include "../PicoDefs.hpp"
//#include "../hardware/memlnaut/display.hpp"
#include "../hardware/memlnaut/display/MessageView.hpp"

#include "../interface/UARTInput.hpp"
#include "../interface/MIDIInOut.hpp"

#include "../hardware/memlnaut/display/MessageView.hpp"
#include "../hardware/memlnaut/display/BarGraphView.hpp"
#include "../hardware/memlnaut/display/RLView.hpp"
#include "../hardware/memlnaut/display/BlockSelectView.hpp"
#include "../hardware/memlnaut/display/SingleSelectView.hpp"
#include "../hardware/memlnaut/display/RotarySelectView.hpp"
#include "../hardware/memlnaut/display/NameInputView.hpp"
#include "../hardware/memlnaut/display/CCSelectView.hpp"
#include "InterfaceRLFileFormat.hpp"

#define RL_MEM __not_in_flash("rlmem")

struct trainStatelessRLItem {
    std::vector<float> input ;
    std::vector<float> action;
    float reward;
};

class InterfaceRL : public InterfaceBase
{
public:

    using OnMIDICtrlCallback = std::function<void(uint8_t)>;

    static constexpr size_t kMaxNNInputs = 10;

    enum class INPUT_MODES {
        JOYSTICK,
        MACHINE_LISTENING,
        JOYSTICK_AND_MACHINE_LISTENING,
        SERIAL_INPUT
    };

    enum class INPUT_SOURCE : uint8_t {
        JOYSTICK_3D = 0,
        JOYSTICK_4D,
        MACHINE_LISTENING,
        MIDI_1CC,
        MIDI_3CC,
        MIDI_8CC,
        COMBINED,
        COUNT
    };

    enum class MEMORY_STORE_MODES {
        ADD,
        REPLACE_5_PERCENT,
        REPLACE_10_PERCENT,
        REPLACE_15_PERCENT,
        REWARD_DECAY_10_PERCENT,
        REWARD_DECAY_20_PERCENT
    };

    // What the "thumbs down" (MomA2) toggle does. AVOID is the historical default.
    // The two RANDOMISE modes drop the avoidance signal entirely in favour of a
    // "positive feedback + randomisation" exploration workflow (see
    // docs/dislike_system_design_space.md).
    enum class FEEDBACK_MODE : uint8_t {
        AVOID = 0,          // down = negative reward / geometric push away (current behaviour)
        RANDOMISE_OUTPUTS,  // down = bypass MLP, hold static random outputs (re-roll on each down); up = keep at current input
        RANDOMISE_MLP       // down = snapshot+randomise the live net (re-roll via left toggle); up/drag = keep & restore; down again = cancel
    };

   InterfaceRL() : InterfaceBase()
//    , ou_noise(0.02f, 0.0f, 0.2f, 0.001f, 0.0f)
{

    }
    void setup(size_t n_inputs, size_t n_outputs);

    void optimise();

    inline void setState(const size_t index, float value) {
        controlInput[index] = value;
        newInput = true;
    }

    // Force the next loop to regenerate + re-send the action, even if no input changed.
    // Use when an output-stage parameter (e.g. a fade/home value) changes.
    inline void markInputDirty() { newInput = true; }

    void readAnalysisParameters(std::vector<float> params) override;

    void generateAction(bool donthesitate=false);

    inline void optimiseSometimes() {
        if (learningPaused_) return;   // paused while exploring (RANDOMISE_OUTPUTS / RANDOMISE_MLP)
        if (optimiseCounter>=optimiseDivisor) {
            optimise();
            optimiseCounter=0;
            newInput = true;
        }else{
            optimiseCounter++;
        }
    }

    void storeExperience(float reward, std::vector<float> &experienceState, std::vector<float> &experienceAction );

    #define randomWeightVariance 1.f

    inline void randomiseTheNetwork()
    {
        synthMapping->RandomiseWeightsAndBiasesLin(-0.9f,1.1f, -0.9f, 0.3f);
        newInput = true;
        resetMinMaxFlag = true;
    }


    inline void joltNetworks()
    {
        synthMapping->PurturbWeights(500);
        if (nnOutputsGraphView) nnOutputsGraphView->setLastAction("jolt");
        if (msgView) msgView->post("Jolting network");
    }

    inline void setOptimiseDivisor(size_t newDiv) {
        optimiseDivisor = newDiv;
    }

    void setOptimiseDivisorInterf(float value);

    inline void forgetMemory() {
        replayMem.clear();
    }

    inline void setRewardScale(float scale) {
        rewardScale = scale;
    }

    inline void setLRScale(const float scale) {
        learningRateScaled = learningRate * scale;
        String msg = "LR scale: " + String(scale);
        if (msgView) msgView->post(msg);
    }

    void setRewardScaleInterf(float value);

    inline void setNoiseLevel(float level) {
        level *= 0.5f;
        if (level < 0.02f) {
            level = 0.f;
            if (msgView) msgView->post("Noise off");
        }
        String msg = "OU Sigma: " + String(level, 4);
        if (msgView) msgView->post(msg);
        for(auto& ou_noise: ou_noises) {
            ou_noise->setSigma(level);
        }
        if (nnOutputsGraphView) nnOutputsGraphView->setNoiseActive(level > 0.f);
    }

    void bind_RL_interface(INPUT_MODES input_mode = INPUT_MODES::JOYSTICK, bool joystick4D = false);

    void bindInterface(INPUT_MODES input_mode = INPUT_MODES::JOYSTICK,bool joystick4D = false) {
        bind_RL_interface(input_mode, joystick4D);
    }

    void bindInterface(bool disable_joystick=false, bool joystick4D = false) {
        bind_RL_interface(disable_joystick ? INPUT_MODES::MACHINE_LISTENING : INPUT_MODES::JOYSTICK, joystick4D);
    }
    

    void bindUARTInput(std::shared_ptr<UARTInput> uart_input,
        const std::vector<size_t>& kUARTListenInputs)
    {
        uart_input->SetCallback([this](size_t channel, float value) {
            // Serial.println("UART input: " + String(channel) + " value: " + String(value));
            if (channel < controlInput.size()) {
                setState(channel, value);
            }
        });
    }
    
    void bindMIDI(std::shared_ptr<MIDIInOut> midi_interf, bool enableFootcontroller=false);

    void setModeInfo(const String& modeRoot, const String& modeTag);

    using ExtraSaveDataFn = std::function<std::vector<uint8_t>()>;
    using ExtraLoadDataFn = std::function<void(const uint8_t*, uint16_t, uint16_t)>;
    void setExtraSaveCallback(ExtraSaveDataFn fn) { _extraSaveFn = fn; }
    void setExtraLoadCallback(ExtraLoadDataFn fn) { _extraLoadFn = fn; }

    using RVCallback = std::function<void(float)>;
    void setRVX1Override(RVCallback fn) { rvX1Override = std::move(fn); }
    void setRVY1Override(RVCallback fn) { rvY1Override = std::move(fn); }
    void setRVZ1Override(RVCallback fn) { rvZ1Override = std::move(fn); }

    void setActiveDims(std::vector<bool> dims) { activeDims_ = std::move(dims); }

    // Selects what the thumbs-down toggle does (see FEEDBACK_MODE). Switching while
    // an exploration is in flight aborts it cleanly (restores the net, resumes learning).
    void setFeedbackMode(FEEDBACK_MODE m) {
        if (explore_active_) _abort_explore();
        feedbackMode_ = m;
    }
    FEEDBACK_MODE getFeedbackMode() const { return feedbackMode_; }
    // Adds a rotary-select settings page ("Down Action": Avoid / Rand Out / Rand MLP).
    void addFeedbackModeView();

    std::function<void(std::vector<float>&)> inputInjectionHook;

    void trigger_like();
    void trigger_dislike();

    inline void getAction(std::vector<float> &out_action) {
        out_action = action;
    }

    size_t getActiveInputCount() const {
        switch (input_source_) {
            case INPUT_SOURCE::JOYSTICK_3D:       return 3;
            case INPUT_SOURCE::JOYSTICK_4D:       return 4;
            case INPUT_SOURCE::MACHINE_LISTENING: return 6;
            case INPUT_SOURCE::MIDI_1CC:          return 1;
            case INPUT_SOURCE::MIDI_3CC:          return 3;
            case INPUT_SOURCE::MIDI_8CC:          return 8;
            case INPUT_SOURCE::COMBINED:          return kMaxNNInputs;
            default:                              return kMaxNNInputs;
        }
    }
    const std::vector<float>& getControlInput() const { return controlInput; }

    // Recompute the unused-input pad value. Done only when the input mode changes (not per
    // frame). Scales as 1.1/n_unused so the total constant injected into layer 1 stays
    // bounded regardless of how many dims are unused — avoids over-driving the net.
    void updateUnusedInputDefault() {
        const size_t used   = getActiveInputCount();
        const size_t unused = (used < kMaxNNInputs) ? (kMaxNNInputs - used) : 0;
        unusedInputDefault_ = (unused > 0) ? (1.1f / static_cast<float>(unused)) : 0.f;
    }

    void setInputSource(INPUT_SOURCE src) {
        input_source_ = src;
        updateUnusedInputDefault();
        saveInputSource();
        if (nnInputsGraphView) nnInputsGraphView->setNumDisplayBars(getActiveInputCount());
    }
    INPUT_SOURCE getInputSource() const   { return input_source_; }
    void setHasMachineListening(bool v)   { hasMachineListening_ = v; }
    void addInputSourceView(bool includeCCSelect = true);

    void SetMIDI5Callback(OnMIDICtrlCallback _cb_) {
        midi5cb = _cb_;
    }    
    void SetMIDI6Callback(OnMIDICtrlCallback _cb_) {
        midi6cb = _cb_;
    }    

    // Display views
    std::shared_ptr<MessageView> msgView;
    std::shared_ptr<BlockSelectView> fileSaveView;
    std::shared_ptr<BlockSelectView> fileLoadView;
    std::shared_ptr<NameInputView> nameInputView;
    std::shared_ptr<BarGraphView> nnInputsGraphView;
    std::shared_ptr<RLView> nnOutputsGraphView;
    std::shared_ptr<SingleSelectView> memoryStoreModeView;
    std::shared_ptr<CCSelectView> ccSelectView;
    std::shared_ptr<RotarySelectView> feedbackModeView;

    const std::vector<float>& getLastAction() const { return action; }

protected:
    // Helper methods for trigger actions
    void _perform_like_action();
    void _perform_dislike_action();
    void _perform_randomiseRL_action();

    // Feedback-mode dispatch (runs in loopCallback, thread context — safe to touch replayMem/MLP).
    void _feedback_up();          // thumbs up   (MomA1)
    void _feedback_down();        // thumbs down (MomA2)
    void _feedback_drag_store();  // joystick-click / Tog-A1 drag release
    void _refresh_mem_counts();
    // RANDOMISE_OUTPUTS helpers
    void _enter_randomise_outputs();
    void _roll_static_outputs();
    // RANDOMISE_MLP helpers
    void _enter_randomise_mlp();
    void _cancel_explore();       // down-while-in-temp: discard, restore original net
    // shared commit/teardown
    void _commit_explore(std::vector<float>& inputPos, std::vector<float>& outputVal);
    void _restore_after_explore();
    void _abort_explore();        // forced teardown (e.g. mode switched mid-explore)
    bool _save_RL_to_SD(String id);
    bool _load_RL_from_SD(String id);
    void _forget_replay_mem_interf();
    void _saveSlotNames();
    void _loadSlotNames();

    static constexpr int kNumSlots = 8;
    String slotNames[kNumSlots];
    int pendingSaveSlot = -1;
    

private:

    OnMIDICtrlCallback midi5cb = nullptr;
    OnMIDICtrlCallback midi6cb = nullptr;

    RVCallback rvX1Override;
    RVCallback rvY1Override;
    RVCallback rvZ1Override;

    static constexpr size_t bias=1;

    size_t optimiseDivisor = 1;
    size_t optimiseCounter = 0;
    bool newInput=false;

    bool actionBeingDragged=false;

    // Feedback-mode / exploration state
    FEEDBACK_MODE feedbackMode_ = FEEDBACK_MODE::AVOID;
    bool explore_active_ = false;   // inside a RANDOMISE_OUTPUTS static hold or RANDOMISE_MLP temp net
    bool learningPaused_ = false;   // optimise() suspended while exploring
    std::vector<float> staticRandomOut_;              // held output in RANDOMISE_OUTPUTS
    MLP<float>::mlp_weights weightSnapshot_;          // original net, saved in RANDOMISE_MLP

    std::vector<size_t> itemsToRemove;

    float raw_joystick_[4] = {};
    float raw_ml_[6]       = {};
    float raw_midi_[8]     = {};
    INPUT_SOURCE input_source_ = INPUT_SOURCE::JOYSTICK_3D;
    // Constant used to pad the unused NN input dims; recomputed only on input-mode change.
    float unusedInputDefault_ = 0.5f;

    bool hasMachineListening_ = false;
    static constexpr const char* kInputSourceFile = "/input_source.bin";
    void assembleInputs();
    void copyAndZero(const float* src, size_t n);
    void saveInputSource();
    void loadInputSource();
    void saveCCNumbers();
    void loadCCNumbers();

    size_t analysisParamsOffset = 0;

    MEMORY_STORE_MODES memoryStoreMode = MEMORY_STORE_MODES::REPLACE_10_PERCENT;
    std::array<String, 6> memOptions = {"Add", "Replace 5%", "Replace 10%", "Replace 15%", "Reward Decay 10%", "Reward Decay 20%"};
    static constexpr float kGeometricPushScale = 0.5f;
    static constexpr size_t kMaxDislikeMultiplier = 16;
    size_t dislikeMultiplier_{1};
    static constexpr size_t kCentroidK = 4;
    std::vector<bool> activeDims_;
    bool removeItemsAtDistance(std::vector<float> &experienceState, const float distThreshold, const float reward);
    void decayItemsAtDistance(std::vector<float> &experienceState, const float distThreshold);





    std::vector<size_t> layers_nodes;

    const bool use_constant_weight_init = false;
    const float constant_weight_init = 0;

    std::shared_ptr<MLP<float> > synthMapping;

    float learningRate = 1e-3;
    float learningRateScaled = learningRate;
    std::vector<float> action;

    ReplayMemory<trainStatelessRLItem> replayMem;
    static constexpr size_t memoryLimit = 64;
    static constexpr size_t batchSize = 8;

    std::vector<float> mappingOutput;
    std::vector<float> controlInput;
    std::vector<float> savedAction;


    float rewardScale = 1.0f;

    // OrnsteinUhlenbeckNoise ou_noise;
    std::vector<std::unique_ptr<OrnsteinUhlenbeckNoise>> ou_noises;

    bool resetMinMaxFlag = false;

    // Deferred actions: set from ISR, consumed in main-loop loopCallback before optimise()
    volatile bool pendingLike_{false};
    volatile bool pendingDislike_{false};
    volatile bool pendingDragStore_{false};   // drag-release: store savedAction

    spin_lock_t *mlpActive;

    String _modeRoot{"mlp_rl"};
    String _modeTag{"Unknown"};
    ExtraSaveDataFn _extraSaveFn;
    ExtraLoadDataFn _extraLoadFn;

};

#endif // INTERFACERL_HPP