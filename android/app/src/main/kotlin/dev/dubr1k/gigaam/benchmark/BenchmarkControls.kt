package dev.dubr1k.gigaam.benchmark

import android.content.Intent
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.DialogProperties
import dev.dubr1k.gigaam.diagnostics.Diagnostics
import dev.dubr1k.gigaam.share.shareFileIntent
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
internal fun BenchmarkControls(enabled: Boolean) {
    val context = LocalContext.current
    val view = LocalView.current
    val scope = rememberCoroutineScope()
    var shown by rememberSaveable { mutableStateOf(false) }
    var running by remember { mutableStateOf(false) }
    var mode by remember { mutableStateOf(BenchMode.COMPARE) }
    var npuFirst by remember { mutableStateOf(false) }
    var speakers by remember { mutableStateOf(false) }
    var uri by remember { mutableStateOf<Uri?>(null) }
    var status by remember { mutableStateOf("") }
    var report by remember { mutableStateOf<String?>(null) }
    var saved by remember { mutableStateOf(false) }
    var task by remember { mutableStateOf<Job?>(null) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { value ->
        if (value != null) { uri = value; status = "Файл выбран" }
    }
    LaunchedEffect(shown) {
        if (shown && !running && report == null) {
            try {
                report = withContext(Dispatchers.IO) { BenchmarkReport.read(context.applicationContext) }
                saved = report != null
            } catch (e: CancellationException) { throw e }
            catch (_: Exception) { status = "Не удалось открыть последний отчёт" }
        }
    }
    DisposableEffect(running) {
        val previous = view.keepScreenOn
        if (running) view.keepScreenOn = true
        onDispose { view.keepScreenOn = previous }
    }

    TextButton(enabled = enabled, onClick = { shown = true }) { Text("Бенчмарк CPU / NPU") }
    if (shown) AlertDialog(
        onDismissRequest = { if (!running) shown = false },
        properties = DialogProperties(dismissOnBackPress = !running, dismissOnClickOutside = !running),
        title = { Text("Бенчмарк CPU / NPU") },
        text = {
            Column(Modifier.heightIn(max = 410.dp).verticalScroll(rememberScrollState())) {
                if (!running) {
                    Text("Одна запись до 3 минут, одна модель FP32. Для сравнения нагрева запускай режимы отдельно, остудив телефон между ними.")
                    if (Diagnostics.enabled) Text("Подробный журнал включён: для точных замеров лучше выключить его.")
                    TextButton(onClick = { picker.launch(arrayOf("audio/*", "video/*")) }) {
                        Text(if (uri == null) "Выбрать запись" else "Выбрать другую запись")
                    }
                    val modes = listOf(
                        BenchMode.COMPARE to "Сравнить: 1 холодный + 2 повторных на каждом",
                        BenchMode.SOAK_CPU to "Нагрузка CPU: около 2 минут",
                        BenchMode.SOAK_NPU to "Нагрузка Hexagon: около 2 минут",
                    )
                    for ((key, label) in modes) Row {
                        RadioButton(selected = mode == key, onClick = { mode = key })
                        Text(label)
                    }
                    Row {
                        Switch(checked = speakers, onCheckedChange = { speakers = it })
                        Text("С разделением спикеров")
                    }
                    if (mode == BenchMode.COMPARE) Row {
                        Switch(checked = npuFirst, onCheckedChange = { npuFirst = it })
                        Text("Начать с Hexagon")
                    }
                } else CircularProgressIndicator()
                if (status.isNotBlank()) Text(status)
                report?.let { Text(it) }
            }
        },
        confirmButton = {
            Column {
                if (!running && report != null) TextButton(onClick = {
                    scope.launch {
                        try {
                            val value = checkNotNull(report)
                            val file = withContext(Dispatchers.IO) {
                                if (!saved) BenchmarkReport.save(context.applicationContext, value)
                                BenchmarkReport.file(context.applicationContext)
                            }
                            saved = true
                            context.startActivity(Intent.createChooser(shareFileIntent(context, file, "text/plain"), "Бенчмарк GigaAM"))
                        } catch (e: CancellationException) { throw e }
                        catch (_: Exception) { status = "Не удалось открыть экспорт" }
                    }
                }) { Text("Поделиться TXT") }
                if (running) TextButton(onClick = { status = "Жду окончания текущей операции…"; task?.cancel() }) { Text("Остановить") }
                else TextButton(enabled = enabled && uri != null, onClick = {
                    val input = uri ?: return@TextButton
                    val selected = mode
                    val withSpeakers = speakers
                    val first = npuFirst
                    running = true
                    status = "Подготовка…"
                    task = scope.launch {
                        try {
                            val (result, onDisk) = withContext(Dispatchers.IO) {
                                val worker = coroutineContext
                                val value = Benchmark(context.applicationContext).run(input, selected, withSpeakers, first,
                                    active = { worker.ensureActive() },
                                    progress = { text -> scope.launch { if (running) status = text } },
                                )
                                val written = try {
                                    BenchmarkReport.save(context.applicationContext, value)
                                    true
                                } catch (e: Exception) {
                                    Diagnostics.error("BENCHMARK_SAVE", e)
                                    false
                                }
                                value to written
                            }
                            report = result
                            saved = onDisk
                            status = if (onDisk) "Последний отчёт сохранён на телефоне"
                                     else "Не удалось сохранить отчёт. Можно повторить через «Поделиться TXT»."
                        } catch (e: CancellationException) {
                            status = "Остановлено"
                            throw e
                        } catch (e: Exception) {
                            status = e.message ?: e.javaClass.simpleName
                        } finally {
                            running = false
                        }
                    }
                }) { Text("Запустить") }
            }
        },
        dismissButton = { if (!running) TextButton(onClick = { shown = false }) { Text("Закрыть") } },
    )
}
