package dev.dubr1k.gigaam.core.asr

import dev.dubr1k.gigaam.core.media.WavDecoder
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class HexagonWindowParityTest {
    @Test
    fun originalAudioLengthSurvivesPaddingInTheAndroidPipeline() {
        val encoder = System.getProperty("gigaam.v4Encoder").orEmpty()
        val advance = System.getProperty("gigaam.v4Advance").orEmpty()
        val vocab = System.getProperty("gigaam.v4Vocab").orEmpty()
        assumeTrue(listOf(encoder, advance, vocab).all { it.isNotBlank() && File(it).isFile })
        val vocabulary = Vocabulary.parse(File(vocab).readText())
        val recording = checkNotNull(javaClass.classLoader?.getResourceAsStream("asr/liquid_smoke.wav"))
            .use { WavDecoder().decode(it.readBytes()) }
        val baseline = GigaAmRnntRecognizer(encoder, advance, vocabulary).use {
            TranscriptionPipeline(it).transcribe(recording)
        }
        val padded = GigaAmRnntRecognizer(
            encoder, advance, vocabulary,
            encoderWindowFrames = 2240,
            setupEncoder = { _, opts ->
                opts.setSymbolicDimensionValue("batch_size", 1)
                opts.setSymbolicDimensionValue("seq_len", 2240)
            },
        ).use { TranscriptionPipeline(it).transcribe(recording) }
        assertTrue("The reference must contain actual speech", baseline.text.isNotBlank())
        assertEquals(baseline.segments, padded.segments)
    }
}
