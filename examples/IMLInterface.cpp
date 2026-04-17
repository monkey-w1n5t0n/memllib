#include "IMLInterface.hpp"
#include "../../../nisps/core/mlp.hpp"
#include "../../../nisps/core/dataset.hpp"
#include "../../../nisps/core/compat_memlp.hpp"
#include "../hardware/memlnaut/MEMLNaut.hpp"
#include "../interface/UARTInput.hpp"
#include "../interface/MIDIInOut.hpp"
#include "../hardware/memlnaut/display.hpp"
#include <algorithm>
#include <SD.h>


void IMLInterface::setup(size_t n_inputs, size_t n_outputs)
{
    InterfaceBase::setup(n_inputs, n_outputs);
    // Additional setup code specific to IMLInterface
    n_inputs_ = n_inputs;
    n_outputs_ = n_outputs;

    MLSetup_();
    n_iterations_ = 1000;
    input_state_.resize(n_inputs, 0.5f);
    output_state_.resize(n_outputs, 0);
    // Init/reset state machine
    training_mode_ = INFERENCE_MODE;
    perform_inference_ = true;
    input_updated_ = false;

    zoom_centre_ = std::vector<float>(n_inputs_, 0.5f);
    zoom_enabled_ = false;
    zoom_factor_ = 0.5f;

    DEBUG_PRINTLN("IMLInterface setup done");
    DEBUG_PRINT("Address of n_inputs_: ");
    DEBUG_PRINTLN(reinterpret_cast<uintptr_t>(&n_inputs_));
    DEBUG_PRINT("Inputs: ");
    DEBUG_PRINT(n_inputs_);
    DEBUG_PRINT(", Outputs: ");
    DEBUG_PRINTLN(n_outputs_);


    String FILENAMEROOT="mlp_iml_";
    msgView = std::make_shared<MessageView>("Messages");
    MEMLNaut::Instance()->disp->AddView(msgView);
    fileSaveView = std::make_shared<BlockSelectView>("Save Model", TFT_BLUE);
    fileSaveView->SetOnSelectCallback([this,FILENAMEROOT] (size_t id) {
        fileSaveView->SetMessage("Saving model " + String(id));
        if (MEMLNaut::Instance()->startSD()) {
            // SaveMLPNetworkSD deferred to P3 (NISPS_HAS_FILESYSTEM); stub returns false.
            if (compat_memlp::SaveMLPNetworkSD_stub((FILENAMEROOT + String(id) + String(".bin")).c_str())) {
                fileSaveView->SetMessage("Model saved successfully to slot " + String(id));
            } else {
                fileSaveView->SetMessage("Failed to save model");
            }
            MEMLNaut::Instance()->stopSD();
        } else {
            fileSaveView->SetMessage("SD card error - is it inserted and formatted?");
        }
    });
    MEMLNaut::Instance()->disp->AddView(fileSaveView);

    fileLoadView = std::make_shared<BlockSelectView>("Load Model", TFT_PURPLE);
    fileLoadView->SetOnSelectCallback([this,FILENAMEROOT] (size_t id) {
        fileLoadView->SetMessage("Loading model " + String(id));
        if (MEMLNaut::Instance()->startSD()) {
            // LoadMLPNetworkSD deferred to P3 (NISPS_HAS_FILESYSTEM); stub returns false.
            if (compat_memlp::LoadMLPNetworkSD_stub((FILENAMEROOT + String(id) + String(".bin")).c_str())) {
                fileLoadView->SetMessage("Model loaded successfully ");
            } else {
                fileLoadView->SetMessage("Failed to load model");
            }
            MEMLNaut::Instance()->stopSD();
        } else {
            fileLoadView->SetMessage("SD card error - is it inserted and formatted?");
        }

    });
    MEMLNaut::Instance()->disp->AddView(fileLoadView);

    nnOutputsGraphView = std::make_shared<BarGraphView>("NN Outputs", n_outputs, 4, TFT_GREEN, 0.f, 1.f);
    MEMLNaut::Instance()->disp->AddView(nnOutputsGraphView);

}

// void IMLInterface::setup(size_t n_inputs, size_t n_outputs, std::shared_ptr<display> disp)
// {
//     setup(n_inputs, n_outputs);
//     disp_ = disp;
// }

bool IMLInterface::SetTrainingMode(training_mode_t training_mode)
{
    // DEBUG_PRINT("Training mode: ");
    // DEBUG_PRINTLN(training_mode == INFERENCE_MODE ? "Inference" : "Training");

    bool has_trained = false;

    if (training_mode == INFERENCE_MODE && training_mode_ == TRAINING_MODE) {
        msgView->post("Optimising... ");
        delay(200);
        // Train the network!
        has_trained = MLTraining_();
    }
    training_mode_ = training_mode;

    resetMinMaxFlag = true; // Reset min/max for bar graph

    return has_trained;
}

void IMLInterface::ProcessInput()
{
    // Check if input is updated
    if (perform_inference_ && input_updated_) {
        //  DEBUG_PRINT("Input state: ");
        // for (auto val : input_state_) {
        //     DEBUG_PRINT(val);
        //     DEBUG_PRINT(" ");
        // }
        //  DEBUG_PRINTLN();
        // Only zoom here
        std::vector<float> zoomed_input = input_state_;
        if (zoom_enabled_) {
            zoomed_input = ZoomCoordinates(input_state_, zoom_centre_, zoom_factor_);
            //  DEBUG_PRINT("Zoomed input: ");
            // for (auto val : zoomed_input) {
            //     DEBUG_PRINT(val);
            //     DEBUG_PRINT(" ");
            // }
            //  DEBUG_PRINTLN();
        }
        MLInference_(zoomed_input);
        input_updated_ = false;
    }
}

void IMLInterface::SetInput(size_t index, float value)
{
    //  DEBUG_PRINT("Input ");
    //  DEBUG_PRINT(index);
    //  DEBUG_PRINT(" set to: ");
    //  DEBUG_PRINTLN(value);

    if (index >= n_inputs_) {
         DEBUG_PRINT("Input index ");
         DEBUG_PRINT(index);
         DEBUG_PRINTLN(" out of bounds.");
        return;
    }

    if (value < 0) {
        value = 0;
    } else if (value > 1.0) {
        value = 1.0;
    }
    value *= kMax; // Scale to kMax

    // Update state of input
    input_state_[index] = value;
    input_updated_ = true;
}

bool IMLInterface::SaveInput(saving_mode_t mode)
{
    if (training_mode_ == TRAINING_MODE) {
        if (STORE_VALUE_MODE == mode && perform_inference_) {

             DEBUG_PRINTLN("Move input to position...");
            perform_inference_ = false;
            return true;

        } else if (STORE_POSITION_MODE == mode && !perform_inference_) {

             DEBUG_PRINTLN("Creating example in this position.");
            // Save pair in the dataset
            dataset_->Add(input_state_, output_state_);
            perform_inference_ = true;
            MLInference_(input_state_);
            return true;
        }
        return false;
    } else {
         DEBUG_PRINTLN("Switch to training mode first.");
        return false;
    }
}

bool IMLInterface::ClearData()
{
    if (training_mode_ == TRAINING_MODE) {
         DEBUG_PRINTLN("Clearing dataset...");
        dataset_->Clear();
        return true;
    } else {
         DEBUG_PRINTLN("Switch to training mode first.");
        return false;
    }
}

bool IMLInterface::Randomise()
{
    if (training_mode_ == TRAINING_MODE) {
        DEBUG_PRINTLN("Randomising weights (scale = " + String(randomScale) + ")");
        MLRandomise_();
        MLInference_(input_state_);
        return true;
    } else {
        //randomise the inference model
        // DrawWeightsSpread(0.f) == uniform [-1,1] semantics (same as old DrawWeights)
        mlp_->DrawWeightsSpread(0.f);
        mlp_stored_weights_.resize(mlp_->weight_count());
        mlp_->GetWeightsFlat(std::span<float>{ mlp_stored_weights_ });
        msgView->post("Randomising inference model (scale = " + String(randomScale) + ")");
        return false;
    }
}

void IMLInterface::SetIterations(size_t iterations)
{
    n_iterations_ = iterations;
    DEBUG_PRINT("Iterations set to: ");
    DEBUG_PRINTLN(n_iterations_);
}

void IMLInterface::SetZoomEnabled(bool enabled)
{
    zoom_enabled_ = enabled;
    msgView->post(enabled ? "Zoom enabled" : "Zoom disabled");
    if (enabled) {
        zoom_centre_ = input_state_;
        DEBUG_PRINTLN("Zoom centre: ");
        for (auto val : zoom_centre_) {
            DEBUG_PRINT(val);
            DEBUG_PRINT(" ");
        }
        DEBUG_PRINTLN();
    }
}

void IMLInterface::MLSetup_()
{
    // nisps::core::MLP handles bias internally (per-layer bias vectors).
    // The first layer size is n_inputs_ — NO explicit bias node needed.
    const ActivationFn layers_activfuncs[] = {
        RELU, RELU, RELU, SIGMOID
    };
    const bool use_constant_weight_init = false;
    const float constant_weight_init = 0;
    // Layer size definitions — first entry is raw input count (bias is internal)
    const size_t layers_nodes[] = {
        n_inputs_,
        10, 10, 14,
        n_outputs_
    };

    // Create dataset — input dim = n_inputs_, output dim = n_outputs_
    dataset_ = std::make_unique<nisps::core::Dataset>(n_inputs_, n_outputs_);
    // Create MLP
    mlp_ = std::make_unique<nisps::core::MLP>(
        std::span<const size_t>{ layers_nodes, 5 },
        std::span<const ActivationFn>{ layers_activfuncs, 4 },
        loss::LOSS_MSE,
        use_constant_weight_init,
        constant_weight_init
    );

    // State machine
    randomised_state_ = false;
}

void IMLInterface::MLInference_(std::vector<float> input)
{
    if (!dataset_ || !mlp_) {
        DEBUG_PRINTLN("ML not initialized!");
        return;
    }

    if (input.size() != n_inputs_) {
        DEBUG_PRINT("Input size mismatch - ");
        DEBUG_PRINT("Expected: ");
        DEBUG_PRINT(n_inputs_);
        DEBUG_PRINT(", Got: ");
        DEBUG_PRINTLN(input.size());
        return;
    }

    // nisps::core::MLP handles bias internally — do NOT push_back 1.0f here
    // Perform inference
    std::vector<float> output(n_outputs_);
    mlp_->Infer(std::span<const float>{ input }, std::span<float>{ output });
    // Process inferenced data
    output_state_ = output;
    SendParamsToQueue(output);
    nnOutputsGraphView->UpdateValues(output, resetMinMaxFlag);
    resetMinMaxFlag= false;
}

void IMLInterface::MLRandomise_()
{
    if (!mlp_) {
        DEBUG_PRINTLN("ML not initialized!");
        return;
    }

    // Randomize weights — store flat snapshot before randomising
    mlp_stored_weights_.resize(mlp_->weight_count());
    mlp_->GetWeightsFlat(std::span<float>{ mlp_stored_weights_ });
    // DrawWeightsSpread(0.f) == old DrawWeights() uniform [-1,1] semantics
    mlp_->DrawWeightsSpread(0.f);
    randomised_state_ = true;
    resetMinMaxFlag = true; // Reset min/max for bar graph
}

bool IMLInterface::MLTraining_()
{
    if (!mlp_) {
        DEBUG_PRINTLN("ML not initialized!");
        msgView->post("ML not initialized!");
        return false;
    }
    // Restore old weights
    if (randomised_state_) {
        mlp_->SetWeightsFlat(std::span<const float>{ mlp_stored_weights_ });
    }
    randomised_state_ = false;
    msgView->post("Preparing for training...");

    // Prepare for training — build TrainingPair from dataset ring buffer
    nisps::core::TrainingPair pair;
    dataset_->to_training_pair(pair);
    // Check and report on dataset size
    DEBUG_PRINT("Feature size ");
    DEBUG_PRINT(pair.features.size());
    DEBUG_PRINT(", label size ");
    DEBUG_PRINTLN(pair.labels.size());
    if (!pair.features.size() || !pair.labels.size()) {
        DEBUG_PRINTLN("Empty dataset!");
        msgView->post("Empty dataset!");
        return false;
    }
    DEBUG_PRINT("Feature dim ");
    DEBUG_PRINT(n_inputs_);
    DEBUG_PRINT(", label dim ");
    DEBUG_PRINTLN(n_outputs_);
    if (!n_inputs_ || !n_outputs_) {
        DEBUG_PRINTLN("Empty dataset dimensions!");
        return false;
    }
    msgView->post("Training with " + String(pair.features.size()) + " examples");

    // Training loop
    DEBUG_PRINT("Training for max ");
    DEBUG_PRINT(n_iterations_);
    DEBUG_PRINTLN(" iterations...");
    msgView->post("Max " + String(n_iterations_) + " iterations");
    float loss = mlp_->Train(pair,
            1.f,
            static_cast<int>(n_iterations_),
            0.00001f);
    // DEBUG_PRINT("Trained, loss = ");
    // DEBUG_PRINTLN(loss, 10);
    msgView->post("Trained, loss = " + String(loss, 10));
    return true;
}

void IMLInterface::bindInterface(bool disable_joystick)
{
    // Set up momentary switch callbacks
    MEMLNaut::Instance()->setMomA1Callback([this]() {
        if (this->Randomise()) {
            msgView->post("Randomised");
        }
    });
    MEMLNaut::Instance()->setMomA2Callback([this]() {
        if (this->ClearData()) {
            msgView->post("Dataset cleared");
        }
    });

    // Set up toggle switch callbacks
    MEMLNaut::Instance()->setTogA1Callback([this](bool state) {
        msgView->post(state ? "Training mode" : "Inference mode");
        bool trained = this->SetTrainingMode(state ? TRAINING_MODE : INFERENCE_MODE);
        // if (state == false && trained) {
        //     msgView->post("Model trained");
        // }
    });

    MEMLNaut::Instance()->setTogB2Callback([this](bool state) {
        this->SetZoomEnabled(state);
    });

    MEMLNaut::Instance()->setJoySWCallback([this](bool state) {
        bool saved = this->SaveInput(state ? STORE_VALUE_MODE : STORE_POSITION_MODE);
        if (saved) {
            msgView->post(state ? "Where do you want it?" : "Here!");
        }
    });

    if (!disable_joystick) {

        // Set up joystick callbacks
        MEMLNaut::Instance()->setJoyXCallback([this](float value) {
            this->SetInput(0, value);
        });
        MEMLNaut::Instance()->setJoyYCallback([this](float value) {
            this->SetInput(1, value);
        });
        MEMLNaut::Instance()->setJoyZCallback([this](float value) {
            this->SetInput(2, value);
        });
    }

    // Set up other ADC callbacks
    MEMLNaut::Instance()->setRVZ1Callback([this](float value) {
        // Scale value from 0-1 range to 1-3000
        value = 1.0f + (value * 2999.0f);
        const size_t valInt = static_cast<size_t>(value);
        this->SetIterations(valInt);
        msgView->post("Training iterations = " + String(valInt));
    });
    MEMLNaut::Instance()->setRVX1Callback([this](float value) {
        // Scale value from 0-1 range to 0-1
        this->SetZoomFactor(value);
        msgView->post("Zoom factor = " + String(value));
    });
    MEMLNaut::Instance()->setRVY1Callback([this](float value) {
        // Scale random purturbations from 0-1 range to 0-1
        this->randomScale = value;
        msgView->post("Random scaling = " + String(value));
    });

    // Set up loop callback
    MEMLNaut::Instance()->setLoopCallback([this]() {
        this->ProcessInput();
    });

    MEMLNaut::Instance()->setReSWCallback([this]() {
        msgView->post("Re switch pressed");
    });
}

void IMLInterface::bindUARTInput(std::shared_ptr<UARTInput> uart_input, const std::vector<size_t>& kUARTListenInputs)
{
    if (uart_input) {
        uart_input->SetCallback([this, kUARTListenInputs](size_t sensor_index, float value) {
            // Find param index based on kUARTListenInputs
            auto it = std::find(kUARTListenInputs.begin(), kUARTListenInputs.end(), sensor_index);
            if (it != kUARTListenInputs.end()) {
                size_t param_index = std::distance(kUARTListenInputs.begin(), it);
                DEBUG_PRINTF("Sensor %zu: %f\n", sensor_index, value);
                this->SetInput(param_index, value);
            } else {
                DEBUG_PRINTF("Invalid sensor index: %zu\n", sensor_index);
            }
        });
    }
}

void IMLInterface::bindMIDI(std::shared_ptr<MIDIInOut> midi_interf)
{
    if (midi_interf) {
        midi_interf->SetCCCallback([this](uint8_t cc_number, uint8_t cc_value) {
            DEBUG_PRINTF("MIDI CC %d: %d\n", cc_number, cc_value);
        });
    }
}


std::vector<float> IMLInterface::ZoomCoordinates(const std::vector<float>& coord, const std::vector<float>& zoom_centre, float factor)
{
    // Input validation
    if (coord.size() != zoom_centre.size()) {
        DEBUG_PRINTLN("Warning: ZoomCoordinates - coord and zoom_centre size mismatch");
        return coord;
    }

    if (factor < 0.0f || factor > 1.0f) {
        DEBUG_PRINTLN("Warning: ZoomCoordinates - factor must be between 0 and 1");
        return coord;
    }

    std::vector<float> result;
    result.reserve(coord.size());

    for (size_t i = 0; i < coord.size(); i++) {
        float centre = zoom_centre[i];
        float half_factor = factor * 0.5f;

        // Calculate initial range
        float range_min = centre - half_factor;
        float range_max = centre + half_factor;

        // Adjust centre if range exceeds [0, 1]
        if (range_min < 0.0f) {
            float adjustment = -range_min;
            centre += adjustment;
        } else if (range_max > kMax) {
            float adjustment = range_max - kMax;
            centre -= adjustment;
        }

        // Recalculate adjusted range
        range_min = centre - half_factor;
        range_max = centre + half_factor;

        // Map coordinate from [0, 1] to [range_min, range_max]
        float mapped = range_min + coord[i] * (range_max - range_min);

        // Clamp to [0, 1] as final safety
        mapped = mapped < 0.0f ? 0.0f : (mapped > kMax ? kMax : mapped);

        result.push_back(mapped);
    }

    return result;
}


void IMLInterface::readAnalysisParameters(std::vector<float> params)
{
    // Expecting params size to match n_inputs_
    if (params.size() != n_inputs_) {
        DEBUG_PRINT("Parameter size mismatch - ");
        DEBUG_PRINT("Expected: ");
        DEBUG_PRINT(n_inputs_);
        DEBUG_PRINT(", Got: ");
        DEBUG_PRINTLN(params.size());
        return;
    }

    // Set inputs
    for (size_t i = 0; i < n_inputs_; ++i) {
        SetInput(i, params[i]);
    }
}