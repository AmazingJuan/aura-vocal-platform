#pragma once
#include "aura/core/atomic_rcu_handle.hpp"
#include "aura/core/reclamation_worker.hpp"
#include "aura/core/spsc_retire_ring.hpp"
#include "render_plan.hpp"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_audio_processors/juce_audio_processors.h>
#include <memory>
#include <vector>

namespace aura::host {

class AraPlaybackRenderer;

class AraAudioSource final : public juce::ARAAudioSource {
  public:
    using juce::ARAAudioSource::ARAAudioSource;
    std::shared_ptr<const SourceAudio> audio; // Null while the host withholds the samples
};

// Skeleton of Engine B's document controller (Risk R-03): the full ARA2 object lifecycle with an
// unprocessed renderer, so that hosts can be soak-tested long before there is anything to edit.
class AraDocumentController final : public juce::ARADocumentControllerSpecialisation {
  public:
    using ARADocumentControllerSpecialisation::ARADocumentControllerSpecialisation;

    // Message thread.
    void add_renderer(AraPlaybackRenderer& renderer);
    void remove_renderer(AraPlaybackRenderer& renderer);

  protected:
    juce::ARAAudioSource*
    doCreateAudioSource(juce::ARADocument* document,
                        ARA::ARAAudioSourceHostRef host_ref) noexcept override;
    juce::ARAPlaybackRenderer* doCreatePlaybackRenderer() noexcept override;
    void didEnableAudioSourceSamplesAccess(juce::ARAAudioSource* source, bool enable) override;
    void doUpdateAudioSourceContent(juce::ARAAudioSource* source,
                                    juce::ARAContentUpdateScopes scopes) override;
    void didEndEditing(juce::ARADocument* document) override;
    bool doRestoreObjectsFromStream(juce::ARAInputStream& input,
                                    const juce::ARARestoreObjectsFilter* filter) noexcept override;
    bool doStoreObjectsToStream(juce::ARAOutputStream& output,
                                const juce::ARAStoreObjectsFilter* filter) noexcept override;

  private:
    void update_renderers();

    std::vector<AraPlaybackRenderer*> renderers_;
};

class AraPlaybackRenderer final : public juce::ARAPlaybackRenderer {
  public:
    AraPlaybackRenderer(ARA::PlugIn::DocumentController* controller, AraDocumentController& owner);
    ~AraPlaybackRenderer() override;

    void prepareToPlay(double sample_rate_hz, int max_block_frames, int num_channels,
                       juce::AudioProcessor::ProcessingPrecision precision,
                       AlwaysNonRealtime always_non_realtime) override;
    bool processBlock(juce::AudioBuffer<float>& buffer, juce::AudioProcessor::Realtime realtime,
                      const juce::AudioPlayHead::PositionInfo& position) noexcept override;
    using ARAPlaybackRenderer::processBlock;

    // Message thread. Publishes the regions as they are now.
    void update_plan();

  private:
    AraDocumentController& owner_;
    double sample_rate_hz_ = 0.0;
    juce::SharedResourcePointer<core::ReclamationWorker> reclamation_;
    core::SpscRetireRing retired_;
    core::AtomicRcuHandle<RenderPlan> plan_{retired_};
};

} // namespace aura::host
