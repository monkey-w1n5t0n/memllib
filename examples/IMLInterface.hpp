#ifndef __IML_INTERFACE_HPP__
#define __IML_INTERFACE_HPP__

#include <Arduino.h>
#include "../interface/InterfaceBase.hpp"
#include <memory>
#include "../../../nisps/core/mlp.hpp"
#include "../../../nisps/core/dataset.hpp"
#include "../../../nisps/core/compat_memlp.hpp"
#include "../hardware/memlnaut/display/MessageView.hpp"
#include "../hardware/memlnaut/display/BarGraphView.hpp"
#include "../hardware/memlnaut/display/BlockSelectView.hpp"

// Forward declarations (memlp Dataset/MLP replaced by nisps::core equivalents)
// nisps::core::Dataset and nisps::core::MLP declared via the includes above.
class UARTInput;
class MIDIInOut;
class display;

class IMLInterface : public InterfaceBase
{
public:
    IMLInterface() : InterfaceBase() {}

    void setup(size_t n_inputs, size_t n_outputs) override;
    // void setup(size_t n_inputs, size_t n_outputs, std::shared_ptr<display> disp);

    enum training_mode_t {
        INFERENCE_MODE,
        TRAINING_MODE
    };

    bool SetTrainingMode(training_mode_t training_mode);
    void ProcessInput();
    void SetInput(size_t index, float value);

    enum saving_mode_t {
        STORE_VALUE_MODE,
        STORE_POSITION_MODE
    };

    bool SaveInput(saving_mode_t mode);
    bool ClearData();
    bool Randomise();
    void SetIterations(size_t iterations);
    void SetZoomEnabled(bool enabled);
    void SetZoomFactor(float factor) { zoom_factor_ = factor; }

    // New binding methods
    void bindInterface(bool disable_joystick = false);
    void bindUARTInput(std::shared_ptr<UARTInput> uart_input, const std::vector<size_t>& kUARTListenInputs);
    void bindMIDI(std::shared_ptr<MIDIInOut> midi_interf);

    // Analysis parameters
    void readAnalysisParameters(std::vector<float> params) override;

protected:
    static constexpr float kMax = 2.0f;
    size_t n_inputs_;
    size_t n_outputs_;
    size_t n_iterations_;

    // State machine
    training_mode_t training_mode_;
    bool perform_inference_;
    bool input_updated_;

    // Controls/sensors
    std::vector<float> input_state_;
    std::vector<float> output_state_;

    // MLP core
    std::unique_ptr<nisps::core::Dataset> dataset_;
    std::unique_ptr<nisps::core::MLP>     mlp_;
    std::vector<float>                    mlp_stored_weights_; // flat; see GetWeightsFlat/SetWeightsFlat
    bool randomised_state_;

    // Display reference for binding methods
    std::shared_ptr<display> disp_;
    std::shared_ptr<MessageView> msgView;
    std::shared_ptr<BlockSelectView> fileSaveView;
    std::shared_ptr<BlockSelectView> fileLoadView;
    std::shared_ptr<BarGraphView> nnOutputsGraphView;

    // Zooming
    bool zoom_enabled_;
    float zoom_factor_;
    std::vector<float> zoom_centre_;

    void MLSetup_();
    void MLInference_(std::vector<float> input);
    void MLRandomise_();
    bool MLTraining_();
    std::vector<float> ZoomCoordinates(const std::vector<float>& coord, const std::vector<float>& zoom_centre, float factor);

    float randomScale=1.f;

    bool resetMinMaxFlag=false;
};

#endif  // __IML_INTERFACE_HPP__