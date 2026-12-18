package dev.dubr1k.gigaam.core.asr

import dev.dubr1k.gigaam.core.features.LogMelFeatures
import dev.dubr1k.gigaam.core.media.AudioClip

/**
 * Полный путь «аудио → текст» без Android-зависимостей: VAD находит речь,
 * каждое окно уходит в распознаватель, результаты склеиваются с таймкодами
 * исходного файла.
 *
 * Без VAD (или если он не нашёл речи) файл режется на окна фиксированной
 * длины: так ведёт себя desktop-ядро, и это лучше, чем отдать пустой ответ на
 * запись, где VAD ошибся.
 */
class TranscriptionPipeline(
    private val recognizer: Recognizer,
    private val features: LogMelFeatures = LogMelFeatures(),
    private val vad: VadDetector? = null,
    private val sampleRate: Int = VadSegmentation.SAMPLE_RATE,
    private val fallbackWindowSeconds: Double = 20.0,
    private val trace: ((String) -> Unit)? = null,
) {

    /**
     * [listener] получает прогресс и каждую готовую реплику — по ним экран
     * показывает текст по мере распознавания.
     */
    fun transcribe(clip: AudioClip, listener: TranscriptionListener? = null): Transcript {
        val duration = clip.samples.size.toDouble() / clip.sampleRate
        if (clip.samples.isEmpty()) return Transcript(emptyList(), 0.0)

        val vadStart = System.nanoTime()
        trace?.invoke("WINDOWING_BEGIN mode=" + if (vad == null) "fixed" else "vad")
        val regions = speechRegions(clip)
        trace?.invoke("WINDOWING_END windows=" + regions.size + " ms=" + ms(vadStart))
        val segments = regions.mapIndexedNotNull { index, region ->
            val start = System.nanoTime()
            val window = slice(clip, region)
            trace?.invoke("WINDOW_BEGIN index=" + index + " from_s=" + region.startSeconds +
                " to_s=" + region.endSeconds + " samples=" + window.size)
            if (window.isEmpty()) {
                trace?.invoke("WINDOW_SKIP index=" + index + " reason=empty_pcm")
                return@mapIndexedNotNull null
            }
            val windowFeatures = features.extract(window)
            trace?.invoke("FEATURES_END index=" + index + " frames=" + windowFeatures.size + " ms=" + ms(start))
            if (windowFeatures.isEmpty()) {
                trace?.invoke("WINDOW_SKIP index=" + index + " reason=empty_features")
                return@mapIndexedNotNull null
            }
            val result = recognizer.recognize(windowFeatures)
            trace?.invoke("WINDOW_END index=" + index + " tokens=" + result.tokens.size +
                " encoded_frames=" + result.outputFrames + " ms=" + ms(start) + " blank=" + result.text.isBlank())
            if (result.text.isBlank()) return@mapIndexedNotNull null
            val segment = TranscriptSegment(
                startSeconds = region.startSeconds,
                endSeconds = region.endSeconds,
                text = result.text,
            )
            listener?.onSegment(segment)
            listener?.onProgress(region.endSeconds)
            segment
        }

        return Transcript(segments, duration)
    }

    fun prefixTexts(clip: AudioClip, segment: TranscriptSegment, fractions: List<Double>): List<String>? {
        val rnnt = recognizer as? GigaAmRnntRecognizer ?: return null
        val window = slice(clip, SpeechRegion(segment.startSeconds, segment.endSeconds))
        if (window.isEmpty()) return null
        return rnnt.prefixTexts(features.extract(window), fractions)
    }

    private fun ms(start: Long): Long = (System.nanoTime() - start) / 1_000_000L

    private fun speechRegions(clip: AudioClip): List<SpeechRegion> {
        val source = vad ?: return fixedWindows(clip)
        val probabilities = source.speechProbabilities(clip.samples, clip.sampleRate)
        trace?.invoke("VAD_RESULT frames=" + probabilities.size)
        if (probabilities.isEmpty()) return fixedWindows(clip)

        val regions = SpeechRegionMerger.merge(
            VadSegmentation.speechRegions(probabilities, waveformLength = clip.samples.size.toLong()),
            audioDuration = clip.samples.size.toDouble() / sampleRate,
        )
        return regions.ifEmpty { trace?.invoke("VAD_EMPTY use=fixed_windows"); fixedWindows(clip) }
    }

    private fun fixedWindows(clip: AudioClip): List<SpeechRegion> {
        val duration = clip.samples.size.toDouble() / clip.sampleRate
        if (duration <= fallbackWindowSeconds) return listOf(SpeechRegion(0.0, duration))

        val windows = ArrayList<SpeechRegion>()
        var start = 0.0
        while (start < duration) {
            val end = minOf(start + fallbackWindowSeconds, duration)
            if (end - start > 0.2) windows += SpeechRegion(start, end)
            start = end
        }
        return windows
    }

    /** Сэмплы региона; если частота не та, что ждёт модель, окно приводится грубо — ресемплер живёт в `core/media`. */
    private fun slice(clip: AudioClip, region: SpeechRegion): FloatArray {
        val from = (region.startSeconds * clip.sampleRate).toInt().coerceIn(0, clip.samples.size)
        val to = (region.endSeconds * clip.sampleRate).toInt().coerceIn(from, clip.samples.size)
        return clip.samples.copyOfRange(from, to)
    }
}
