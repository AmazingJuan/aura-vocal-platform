#include "ara_document.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <utility>

namespace aura::host {

namespace {

constexpr int kArchiveVersion = 1;
constexpr int kReadFrames = 1 << 16;

std::shared_ptr<const SourceAudio> read_source(juce::ARAAudioSource& source) {
    juce::ARAAudioSourceReader reader(&source);
    const int num_channels = source.getChannelCount();
    const auto frames = static_cast<int64_t>(source.getSampleCount());
    auto audio = std::make_shared<SourceAudio>();
    audio->sample_rate_hz = source.getSampleRate();
    audio->channels.assign(static_cast<std::size_t>(num_channels),
                           std::vector<float>(static_cast<std::size_t>(frames)));
    std::vector<float*> block(audio->channels.size());
    for (int64_t first = 0; first < frames; first += kReadFrames) {
        for (std::size_t c = 0; c < block.size(); ++c) {
            block[c] = audio->channels[c].data() + first;
        }
        const auto count = static_cast<int>(std::min<int64_t>(kReadFrames, frames - first));
        if (!reader.isValid() || !reader.read(block.data(), num_channels, first, count)) {
            return nullptr;
        }
    }
    return audio;
}

} // namespace

void AraDocumentController::add_renderer(AraPlaybackRenderer& renderer) {
    renderers_.push_back(&renderer);
}

void AraDocumentController::remove_renderer(AraPlaybackRenderer& renderer) {
    std::erase(renderers_, &renderer);
}

void AraDocumentController::update_renderers() {
    for (AraPlaybackRenderer* const renderer : renderers_) {
        renderer->update_plan();
    }
}

juce::ARAAudioSource*
AraDocumentController::doCreateAudioSource(juce::ARADocument* document,
                                           ARA::ARAAudioSourceHostRef host_ref) noexcept {
    return new AraAudioSource(document, host_ref); // The ARA library takes ownership
}

juce::ARAPlaybackRenderer* AraDocumentController::doCreatePlaybackRenderer() noexcept {
    return new AraPlaybackRenderer(getDocumentController(), *this); // As above
}

void AraDocumentController::didEnableAudioSourceSamplesAccess(juce::ARAAudioSource* source,
                                                              bool enable) {
    static_cast<AraAudioSource*>(source)->audio = enable ? read_source(*source) : nullptr;
    update_renderers();
}

void AraDocumentController::doUpdateAudioSourceContent(juce::ARAAudioSource* source,
                                                       juce::ARAContentUpdateScopes scopes) {
    if (scopes.affectSamples() && source->isSampleAccessEnabled()) {
        static_cast<AraAudioSource*>(source)->audio = read_source(*source);
        update_renderers();
    }
}

void AraDocumentController::didEndEditing(juce::ARADocument* /*document*/) {
    update_renderers();
}

// Nothing can be edited yet, so an archive only holds its version.
bool AraDocumentController::doRestoreObjectsFromStream(
    juce::ARAInputStream& input, const juce::ARARestoreObjectsFilter* /*filter*/) noexcept {
    return input.readInt() == kArchiveVersion && !input.failed();
}

bool AraDocumentController::doStoreObjectsToStream(
    juce::ARAOutputStream& output, const juce::ARAStoreObjectsFilter* /*filter*/) noexcept {
    return output.writeInt(kArchiveVersion);
}

AraPlaybackRenderer::AraPlaybackRenderer(ARA::PlugIn::DocumentController* controller,
                                         AraDocumentController& owner)
    : ARAPlaybackRenderer(controller), owner_(owner) {
    reclamation_->register_ring(retired_);
    owner_.add_renderer(*this);
}

AraPlaybackRenderer::~AraPlaybackRenderer() {
    owner_.remove_renderer(*this);
    reclamation_->unregister_ring(retired_);
}

void AraPlaybackRenderer::prepareToPlay(double sample_rate_hz, int /*max_block_frames*/,
                                        int /*num_channels*/,
                                        juce::AudioProcessor::ProcessingPrecision /*precision*/,
                                        AlwaysNonRealtime /*always_non_realtime*/) {
    sample_rate_hz_ = sample_rate_hz;
    update_plan();
}

void AraPlaybackRenderer::update_plan() {
    if (sample_rate_hz_ <= 0.0) {
        return;
    }
    auto plan = std::make_shared<RenderPlan>();
    for (const auto* const region : getPlaybackRegions()) {
        const auto& audio = region->getAudioModification()->getAudioSource<AraAudioSource>()->audio;
        // The skeleton neither resamples nor stretches.
        if (audio == nullptr || audio->sample_rate_hz != sample_rate_hz_) {
            continue;
        }
        const juce::Range<juce::int64> song = region->getSampleRange(sample_rate_hz_);
        const auto source_length =
            static_cast<int64_t>(region->getEndInAudioModificationSamples() -
                                 region->getStartInAudioModificationSamples());
        plan->regions.push_back({song.getStart(),
                                 std::min<int64_t>(song.getLength(), source_length),
                                 region->getStartInAudioModificationSamples(), audio});
    }
    plan_.publish(std::move(plan));
}

bool AraPlaybackRenderer::processBlock(juce::AudioBuffer<float>& buffer,
                                       juce::AudioProcessor::Realtime /*realtime*/,
                                       const juce::AudioPlayHead::PositionInfo& position) noexcept {
    const RenderPlan* const plan = plan_.acquire();
    if (plan == nullptr || !position.getIsPlaying()) {
        buffer.clear();
        return true;
    }
    render_regions(
        *plan, position.getTimeInSamples().orFallback(0),
        {buffer.getArrayOfWritePointers(), static_cast<std::size_t>(buffer.getNumChannels())},
        buffer.getNumSamples());
    return true;
}

} // namespace aura::host

const ARA::ARAFactory* JUCE_CALLTYPE createARAFactory() {
    return juce::ARADocumentControllerSpecialisation::createARAFactory<
        aura::host::AraDocumentController>();
}
