#include "InterfaceRL.hpp"
#include "../utils/sharedMem.hpp" // Required for READ_VOLATILE, sharedMem constants and PERIODIC_DEBUG
#include <Arduino.h>     // Required for Serial, millis, delay
#include "../hardware/memlnaut/MEMLNaut.hpp" // Required for MEMLNaut::Instance()
// display.hpp is included via InterfaceRL.hpp




// Protected helper method implementations
void InterfaceRL::_perform_like_action() {
    static APP_SRAM std::vector<String> likemsgs = {
        "Wow, incredible", "Awesome", "That's amazing", "Unbelievable+",
        "I love it!!", "More of this", "Yes!!!!", "A-M-A-Z-I-N-G",
        "Keep going!", "In flow", "I believe in you",
        "Absolutely brilliant!", "This is perfection!",
        "Stunning work!", "Pure genius!",
        "Keep shining!", "Fantastic!", "Incredible vibes!", "Love this journey!",
        "Super cool!"
    };
    String msg = likemsgs[rand() % likemsgs.size()];
    this->storeExperience(1.f, controlInput, action);
    DEBUG_PRINTLN(msg);
    if (msgView) msgView->post(msg);
}

void InterfaceRL::_perform_dislike_action() {
    static APP_SRAM std::vector<String> dislikemsgs = {
        "oh no!", "Get rid of this sound", 
        "Why even bother?", "New sound please!", "No, please no!!!",
        "Thumbs down", "I'm so sorry", "I'm trying my hardest...",
        "I'm doing the best I can", "Learning...",
	    "I'll try to do better.", "Still figuring things out.",
        "Thanks for the feedback.", "Working on it!", "Oops, my bad.",
        "Learning from this.", "I'll adjust, promise.", "Noted", "Rearranging",
        "Let's move on!"
    };
    String msg = dislikemsgs[rand() % dislikemsgs.size()];
    this->storeExperience(-1.f, controlInput, action);
    DEBUG_PRINTLN(msg);
    if (msgView) msgView->post(msg);
}

void InterfaceRL::_perform_randomiseRL_action() {

    this->randomiseTheNetwork();
    this->generateAction(true);
    DEBUG_PRINTLN("Randomising networks");
    if (msgView) msgView->post("Scrambling the network");
}

// Public trigger methods (updated to call protected helpers)
void InterfaceRL::trigger_like() {
    DEBUG_PRINTLN("Like!");
    _perform_like_action();
    DEBUG_PRINTLN("Liked!");
}

void InterfaceRL::trigger_dislike() {
    DEBUG_PRINTLN("Dislike!");
    _perform_dislike_action();
    DEBUG_PRINTLN("Disliked!");
}

// void InterfaceRL::trigger_randomiseRL() {
//     _perform_randomiseRL_action();
// }


void InterfaceRL::setOptimiseDivisorInterf(float value)
{
    size_t divisor = 1 + (value * 100);
    String msg;
    if (divisor > 90) {
        divisor = 999999;
        msg = "Optimisation paused";
    }else{
        msg = "Optimise every " + String(divisor) + " cycles";
    }
    if (msgView) msgView->post(msg);
    this->setOptimiseDivisor(divisor);
    DEBUG_PRINTLN(msg);
}


void InterfaceRL::bind_RL_interface(INPUT_MODES input_mode, bool joystick4D) {

    // Set up momentary switch callbacks
    MEMLNaut::Instance()->setMomA1Callback([this]() { // scr_ref no longer captured directly
        if (MEMLNaut::Instance()->getMOMA1State()) {
            this->trigger_like();
        }
    });
    MEMLNaut::Instance()->setMomA2Callback([this]() { // scr_ref no longer captured directly
        if (MEMLNaut::Instance()->getMOMA2State()) {
            this->trigger_dislike();
        }
    });
    MEMLNaut::Instance()->setMomB1Callback([this]() { // scr_ref no longer captured directly
        if (MEMLNaut::Instance()->getMOMB1State()) {
            // this->trigger_randomiseRL();
            _perform_randomiseRL_action();            
        }
    });
    MEMLNaut::Instance()->setMomB2Callback([this]() { // scr_ref no longer captured directly
        if (MEMLNaut::Instance()->getMOMB2State()) {
            joltNetworks();
        }
    });


    if (input_mode != INPUT_MODES::MACHINE_LISTENING) {
        MEMLNaut::Instance()->setJoySWCallback([this](bool state) {
            //button down
            if (state) {
                //store output
                savedAction = action;
                actionBeingDragged=true;
                msgView->post("Where do you want it?");
            }else{
                //button up
                if (actionBeingDragged) {
                    this->storeExperience(1.f, controlInput, savedAction);
                    actionBeingDragged=false;
                    msgView->post("Here!");
                }
            }
        });
        // Set up ADC callbacks
        MEMLNaut::Instance()->setJoyXCallback([this](float value) {
            this->setState(0, value);
        });
        MEMLNaut::Instance()->setJoyYCallback([this](float value) {
            this->setState(1, value);
        });
        MEMLNaut::Instance()->setJoyZCallback([this](float value) {
            this->setState(2, value);
        });

        if (joystick4D) {
            MEMLNaut::Instance()->setADC3Callback([this](float value) {
                this->setState(3, value);
            });
        }

        if (input_mode == INPUT_MODES::JOYSTICK_AND_MACHINE_LISTENING) {
            analysisParamsOffset = 3 + (joystick4D ? 1 : 0);
        } else {
            analysisParamsOffset = 0;
        }
    }


    MEMLNaut::Instance()->setTogB1Callback([this](bool state) { // scr_ref no longer captured directly
        if (state) {
            this->_forget_replay_mem_interf();
        }
    });

    MEMLNaut::Instance()->setTogA1Callback([this](bool state) { // scr_ref no longer captured directly
        //tiggle up
        if (state) {
            //store output
            savedAction = action;
            actionBeingDragged=true;
            msgView->post("Where do you want it?");
        }else{
            //button up
            if (actionBeingDragged) {
                this->storeExperience(1.f, controlInput, savedAction);
                actionBeingDragged=false;
                msgView->post("Here!");
            }
        }
    });


    MEMLNaut::Instance()->setRVX1Callback(
        rvX1Override ? rvX1Override : RVCallback([this](float value) { this->setRewardScaleInterf(value); }));

    MEMLNaut::Instance()->setRVY1Callback(
        rvY1Override ? rvY1Override : RVCallback([this](float value) { this->setLRScale(value); }));

    MEMLNaut::Instance()->setRVZ1Callback(
        rvZ1Override ? rvZ1Override : RVCallback([this](float value) { setNoiseLevel(value); }));
    // Set up loop callback
    MEMLNaut::Instance()->setLoopCallback([this]() {
        uint32_t save = spin_lock_blocking(mlpActive);
        this->optimiseSometimes();
        this->generateAction();
        spin_unlock(mlpActive, save);

    });
}


void InterfaceRL::setRewardScaleInterf(float value)
{
    this->setRewardScale(value);
    String msg = "Reward scale: " + String(value);
    if (msgView) msgView->post(msg);
}



void InterfaceRL::_forget_replay_mem_interf()
{
    this->forgetMemory();
    static APP_SRAM std::vector<String> forgetmsgs = {
        "Erasing my memory", "Forgetting everything", "Memory wiped","Thank you Susan?",
        "Starting afresh", "Why care about the past?","Living in the moment"
    };
    String msg = forgetmsgs[rand() % forgetmsgs.size()];

    if (msgView) msgView->post(msg);
}


void InterfaceRL::bindMIDI(std::shared_ptr<MIDIInOut> midi_interf, bool enableFootcontroller)
{
    if (midi_interf && enableFootcontroller) {
        midi_interf->SetCCCallback([this] (uint8_t cc_number, uint8_t cc_value) {
            Serial.printf("MIDI CC %d: %d\n", cc_number, cc_value);
            switch(cc_number) {
                case 1:
                {
                    this->_perform_like_action();
                    break;
                }
                case 2:
                {
                    this->_perform_dislike_action();
                    break;
                }
                case 3:
                {
                    this->_perform_randomiseRL_action();
                    break;
                }
                case 4:
                {
                    this->_forget_replay_mem_interf();
                    break;
                }
                case 5:
                {
                    if (midi5cb) {
                        midi5cb(cc_value);

                    }else{
                        static constexpr float cc_scale = 1.f/(127.f-20.f);
                        // Less than 20 on cc_value is considered 0
                        // scale [20..127] to [0.0, 1.0]
                        if (cc_value < 20) {
                            cc_value = 0;
                        } else {
                            cc_value -= 20; // Shift range to [0, 107]
                        }
                        float scale = static_cast<float>(cc_value) * cc_scale;
                        //this->setRewardScaleInterf(scale);
                        this->setNoiseLevel(scale);
                    }
                    break;
                }
                case 6:
                {
                    if (midi6cb) {
                        midi6cb(cc_value);

                    }else{
                        static constexpr float cc_scale = 1.f/(127.f-20.f);
                        // Less than 20 on cc_value is considered 0
                        // scale [20..127] to [0.0, 1.0]
                        if (cc_value < 20) {
                            cc_value = 0;
                        } else {
                            cc_value -= 20; // Shift range to [0, 107]
                        }
                        float opt = static_cast<float>(cc_value) * cc_scale;
                        this->setOptimiseDivisorInterf(1.f - opt);
                    }
                    break;
                }
            };
        });
    }

    midi_ = midi_interf;
}

void InterfaceRL::setup(size_t n_inputs, size_t n_outputs)
{

    InterfaceBase::setup(n_inputs, n_outputs);

    mlpActive = spin_lock_init(spin_lock_claim_unused(true));

    const ActivationFn activfuncs[] = {
        RELU, RELU, HARDSIGMOID
    };

    layers_nodes = {
        n_inputs,
        16, 16,
        n_outputs
    };

    controlInput.resize(layers_nodes[0]);
    action.resize(n_outputs, 0.5f);  // Initialize action vector with default values
    mappingOutput.resize(n_outputs);

    //init networks
    synthMapping = std::make_shared<nisps::core::MLP>(
        std::span<const size_t>{ layers_nodes.data(), layers_nodes.size() },
        std::span<const ActivationFn>{ activfuncs, 3 },
        loss::LOSS_MSE,
        false,
        0.f
    );

    // synthMapping->InitXavier();
    synthMapping->RandomiseWeightsAndBiasesLin(-1.2f,0.9f, 0, 0.5);

    rewardScale = 1.0f; // Default reward scale

    // randomiseTheNetwork();

    // Memory limit
    replayMem.setMemoryLimit(memoryLimit);

    ou_noises.reserve(n_outputs);
    for(size_t i=0; i < n_outputs; i++) {
        ou_noises.push_back(std::make_unique<OrnsteinUhlenbeckNoise>(0.02f, 0.0f, 0.2f, 0.001f, 0.0f));
    }

    itemsToRemove.reserve(replayMem.getMemoryLimit());

    // GUI
    nnOutputsGraphView = std::make_shared<BarGraphView>("NN Outputs", n_outputs, 4, TFT_GREEN, 0.f, 1.f);
    MEMLNaut::Instance()->disp->AddView(nnOutputsGraphView);
    rlStatsView = std::make_shared<RLStatsView>("RL Stats");
    MEMLNaut::Instance()->disp->AddView(rlStatsView);
    nnInputsGraphView = std::make_shared<BarGraphView>("NN Inputs", n_inputs, 10, TFT_YELLOW, 0.f, 1.f);
    MEMLNaut::Instance()->disp->AddView(nnInputsGraphView);

    memoryStoreModeView = std::make_shared<SingleSelectView>("Mem Mode");
    MEMLNaut::Instance()->disp->AddView(memoryStoreModeView);
    memoryStoreModeView->setOptions(memOptions);
    memoryStoreModeView->setNewVoiceCallback([this](size_t idx) {
        memoryStoreMode = static_cast<MEMORY_STORE_MODES>(idx);
    });

    msgView = std::make_shared<MessageView>("Messages");
    MEMLNaut::Instance()->disp->AddView(msgView);

    fileSaveView = std::make_shared<BlockSelectView>("Save Model", TFT_BLUE);
    fileSaveView->SetOnSelectCallback([this] (size_t id) {
        fileSaveView->SetMessage("Saving model " + String(id));
        uint32_t save = spin_lock_blocking(mlpActive);
        if (MEMLNaut::Instance()->startSD()) {
            if (this->_save_RL_to_SD(String(id))) {
                fileSaveView->SetMessage("Model saved successfully to slot " + String(id));
            } else {
                fileSaveView->SetMessage("Failed to save model");
            }
            MEMLNaut::Instance()->stopSD();
        } else {
            fileSaveView->SetMessage("SD card error - is it inserted and formatted?");
        }
        spin_unlock(mlpActive, save);
    });
    MEMLNaut::Instance()->disp->AddView(fileSaveView);

    fileLoadView = std::make_shared<BlockSelectView>("Load Model", TFT_PURPLE);
    fileLoadView->SetOnSelectCallback([this] (size_t id) {
        fileLoadView->SetMessage("Loading model " + String(id));
        uint32_t save = spin_lock_blocking(mlpActive);
        if (MEMLNaut::Instance()->startSD()) {
            if (this->_load_RL_from_SD(String(id))) {
                fileLoadView->SetMessage("Model loaded successfully ");
            } else {
                fileLoadView->SetMessage("Failed to load model");
            }
            MEMLNaut::Instance()->stopSD();
        } else {
            fileLoadView->SetMessage("SD card error - is it inserted and formatted?");
        }
        spin_unlock(mlpActive, save);

    });
    MEMLNaut::Instance()->disp->AddView(fileLoadView);

    



}


void InterfaceRL::setModeInfo(const String& modeRoot, const String& modeTag) {
    _modeRoot = modeRoot;
    _modeTag = modeTag;
}

bool InterfaceRL::_save_RL_to_SD(String id) {
    String dir = "/" + _modeRoot;
    String path = dir + "/" + id + ".bin";

    if (!SD.exists(dir.c_str())) {
        SD.mkdir(dir.c_str());
    }

    auto file = SD.open(path.c_str(), FILE_WRITE);
    if (!file) {
        Serial.println("Failed to open file for writing: " + path);
        return false;
    }
    file.seek(0);

    MEMLFileHeader header;
    memcpy(header.magic, "MEML", 4);
    header.format_version = MEML_FILE_FORMAT_VERSION;
    memset(header.mode_tag, 0, sizeof(header.mode_tag));
    strncpy(header.mode_tag, _modeTag.c_str(), sizeof(header.mode_tag) - 1);

    std::vector<uint8_t> extraData;
    if (_extraSaveFn) {
        extraData = _extraSaveFn();
    }
    header.extra_size = static_cast<uint16_t>(extraData.size());

    if (file.write((const char*)&header, sizeof(header)) != sizeof(header)) {
        file.close();
        return false;
    }
    if (!extraData.empty()) {
        if (file.write(extraData.data(), extraData.size()) != extraData.size()) {
            file.close();
            return false;
        }
    }

    // SaveMLPNetworkToFile deferred to P3 (NISPS_HAS_FILESYSTEM / SD seam).
    // Stubs return false so the UI shows "Failed" without crashing.
    (void)file;
    file.close();
    nisps::core::platform::log(
        "InterfaceRL: SaveMLPNetworkToFile not available (P2 deferred).");
    return false;
}

bool InterfaceRL::_load_RL_from_SD(String id) {
    String path = "/" + _modeRoot + "/" + id + ".bin";

    auto file = SD.open(path.c_str(), FILE_READ);
    if (!file) {
        Serial.println("File not found: " + path);
        return false;
    }

    MEMLFileHeader header;
    if (file.read((uint8_t*)&header, sizeof(header)) != sizeof(header)) {
        file.close();
        Serial.println("File too small to contain header");
        return false;
    }
    if (memcmp(header.magic, "MEML", 4) != 0) {
        file.close();
        Serial.println("Unrecognised file format (bad magic)");
        return false;
    }
    if (header.format_version > MEML_FILE_FORMAT_VERSION) {
        file.close();
        Serial.println("File saved with newer firmware (version " + String(header.format_version) + ")");
        return false;
    }
    char expected_tag[17] = {};
    strncpy(expected_tag, _modeTag.c_str(), 16);
    if (memcmp(header.mode_tag, expected_tag, 16) != 0) {
        char tag_buf[17] = {};
        memcpy(tag_buf, header.mode_tag, 16);
        file.close();
        Serial.println(String("Wrong mode: file is for '") + tag_buf + "'");
        return false;
    }

    if (header.extra_size > 0) {
        std::vector<uint8_t> extraData(header.extra_size);
        if (file.read(extraData.data(), header.extra_size) != header.extra_size) {
            file.close();
            return false;
        }
        if (_extraLoadFn) {
            _extraLoadFn(extraData.data(), header.extra_size, header.format_version);
        }
    }

    // LoadMLPNetworkFromFile deferred to P3 (NISPS_HAS_FILESYSTEM / SD seam).
    (void)file;
    file.close();
    nisps::core::platform::log(
        "InterfaceRL: LoadMLPNetworkFromFile not available (P2 deferred).");
    return false;
}




void InterfaceRL::optimise() {
    std::vector<size_t> sample = replayMem.sampleIndices(batchSize);
    if (sample.size() >1) {
        //run sample through network
        size_t batchSizePos=0;
        size_t batchSizeNeg=0;
        float avgRewardPos=0.f;
        float avgRewardNeg=0.f;
        // Accumulate positive/negative experience rows (keep as vectors for lifetime).
        std::vector<std::vector<float>> posInputs, posActions;
        std::vector<std::vector<float>> negInputs, negActions;
        posInputs.reserve(sample.size()); posActions.reserve(sample.size());
        negInputs.reserve(sample.size()); negActions.reserve(sample.size());

        for(auto &i: sample) {
            if (replayMem.getItem(i).reward > 0) {
                posInputs.push_back(replayMem.getItem(i).input);
                posActions.push_back(replayMem.getItem(i).action);
                batchSizePos++;
                avgRewardPos+=replayMem.getItem(i).reward;
            }else{
                negInputs.push_back(replayMem.getItem(i).input);
                negActions.push_back(replayMem.getItem(i).action);
                batchSizeNeg++;
                float reward = replayMem.getItem(i).reward;
                avgRewardNeg+=reward;
                //decay towards 0
                const float rewardCom = 1.f+ reward;
                reward = reward + (0.005f * rewardCom);
                replayMem.getItem(i).reward = reward;
                if (reward > -0.01f) {
                    itemsToRemove.push_back(i);
                }
            }
        }

        // Helper: build TrainingPair pointer arrays from row vectors.
        // Pointer arrays live on the stack and are valid for the duration of TrainBatch.
        auto make_training_pair = [](
            const std::vector<std::vector<float>>& inputs,
            const std::vector<std::vector<float>>& labels,
            std::vector<const float*>& feat_ptrs,
            std::vector<const float*>& label_ptrs,
            nisps::core::TrainingPair& pair)
        {
            feat_ptrs.clear();  feat_ptrs.reserve(inputs.size());
            label_ptrs.clear(); label_ptrs.reserve(labels.size());
            for (const auto& row : inputs) feat_ptrs.push_back(row.data());
            for (const auto& row : labels) label_ptrs.push_back(row.data());
            pair.features = std::span<const float* const>{ feat_ptrs.data(), feat_ptrs.size() };
            pair.labels   = std::span<const float* const>{ label_ptrs.data(), label_ptrs.size() };
            pair.weights  = {};
        };

        float lossPositive{0.f};
        float lossNegative{0.f};
        if (batchSizePos > 0){
            avgRewardPos /= static_cast<float>(batchSizePos);
            nisps::core::TrainingPair pairPos;
            std::vector<const float*> fpPos, lpPos;
            make_training_pair(posInputs, posActions, fpPos, lpPos, pairPos);
            // New TrainBatch signature: (data, lr, batch_size, max_iters, min_err)
            // Old was: (pair, lr, max_iters=1, batch_size=batchSize, min_err=0.f, log=false)
            lossPositive = static_cast<float>(
                synthMapping->TrainBatch(pairPos, learningRateScaled * avgRewardPos,
                                        batchSize, 1, 0.f));
        }
        if (batchSizeNeg > 0){
            avgRewardNeg /= static_cast<float>(batchSizeNeg);
            nisps::core::TrainingPair pairNeg;
            std::vector<const float*> fpNeg, lpNeg;
            make_training_pair(negInputs, negActions, fpNeg, lpNeg, pairNeg);
            lossNegative = static_cast<float>(
                synthMapping->TrainBatch(pairNeg, learningRateScaled * 0.3f * avgRewardNeg,
                                        batchSize, 1, 0.f));
        }

        if (replayMem.removeItems(itemsToRemove)) {
            itemsToRemove.clear();
        };

        // if (std::isinf(lossPositive) || std::isnan(lossPositive)) {
        //     Serial.printf("WARNING: Invalid loss detected!\n");
        //     lossPositive = 0.f;
        // }        
        rlStatsView->setLoss(lossPositive);
        // Serial.printf("l %f\n", lossPositive);

    }
}

void InterfaceRL::readAnalysisParameters(std::vector<float> params) {
    //copy analysis parameters into control input vector
    for(size_t i=0; i < params.size(); i++) {
        controlInput[analysisParamsOffset+i] = params[i];
    }
    generateAction(true);
}

void InterfaceRL::generateAction(bool donthesitate) {
    if (newInput || donthesitate) {
        newInput = false;

        if (!actionBeingDragged) {
            synthMapping->Infer(std::span<const float>{ controlInput },
                               std::span<float>{ mappingOutput });
            for(size_t i=0; i < mappingOutput.size(); i++) {
                const float noise = ou_noises[i]->sample();
                mappingOutput[i] += noise;
                if (mappingOutput[i] < 0.f) {
                    mappingOutput[i] = fmod(-mappingOutput[i],1.f); // reflect
                } else if (mappingOutput[i] > 1.f) {
                    mappingOutput[i] = 1.f - fmod(mappingOutput[i], 1.f); // reflect at 1.0
                }
            }
        }
        if (paramTransformHook) paramTransformHook(mappingOutput);
        SendParamsToQueue(mappingOutput);
        action = mappingOutput;
        nnOutputsGraphView->UpdateValues(mappingOutput, resetMinMaxFlag);
        resetMinMaxFlag = false;
        nnInputsGraphView->UpdateValues(controlInput, false);
    }
}

// void InterfaceRL::storeExperience(float reward) {
//     std::vector<float> state = controlInput; 
//     trainStatelessRLItem trainItem = {state, action, reward}; // state is s_t, action is a_t, reward is r_t, nextState is s_t
//     replayMem.add(trainItem, millis());
// }

float euclideanDistance(const std::vector<float>& a, const std::vector<float>& b) {
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

void InterfaceRL::removeItemsAtDistance(std::vector<float> &experienceState, const float distThreshold) {
    std::vector<size_t> indicesToRemove;
    for(size_t i=0; i < replayMem.size(); i++) {
        const trainStatelessRLItem& item = replayMem.getItem(i);   
        float dist = euclideanDistance(item.input, experienceState);
        if (dist < distThreshold) { 
            indicesToRemove.push_back(i); 
            if (msgView) msgView->post("Removing similar memory item");
        }
    }
    replayMem.removeItems(indicesToRemove);             
}

void InterfaceRL::decayItemsAtDistance(std::vector<float> &experienceState, const float distThreshold) {
    std::vector<size_t> indicesToRemove;
    for(size_t i=0; i < replayMem.size(); i++) {
        trainStatelessRLItem& item = replayMem.getItem(i);   
        float dist = euclideanDistance(item.input, experienceState);
        if (dist < distThreshold) { 
            float decayFactor = (dist/distThreshold);
            item.reward *= decayFactor; // Decay reward 
            if (item.reward < 0.05f) {
                indicesToRemove.push_back(i); 
            }
            if (msgView) msgView->post("Decaying memory item");
            Serial.printf("Decayed item %d reward to %f\n", i, item.reward);
        }
    }
    replayMem.removeItems(indicesToRemove);             
}

void InterfaceRL::storeExperience(float reward, std::vector<float> &experienceState, std::vector<float> &experienceAction ) {
    trainStatelessRLItem trainItem = {experienceState, experienceAction, reward * rewardScale}; // state is s_t, action is a_t, reward is r_t, nextState is s_t
    switch(memoryStoreMode) {
        case MEMORY_STORE_MODES::ADD:
            // Already added above
            break;
        case MEMORY_STORE_MODES::REPLACE_5_PERCENT:
        {
            removeItemsAtDistance(experienceState, 0.05f);
            break;
        }
        case MEMORY_STORE_MODES::REPLACE_15_PERCENT:
        {
            removeItemsAtDistance(experienceState, 0.15f);
            break;
        }
        case MEMORY_STORE_MODES::REWARD_DECAY_10_PERCENT:
            decayItemsAtDistance(experienceState, 0.10f);
            break;
        case MEMORY_STORE_MODES::REWARD_DECAY_20_PERCENT:
            decayItemsAtDistance(experienceState, 0.20f);
            break;
    }
    replayMem.add(trainItem, millis());
}
