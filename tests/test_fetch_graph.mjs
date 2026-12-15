import assert from "node:assert/strict";
import { buildSingleFrameFetchPrompt, getFetchSinkId } from "../web/filmlab/fetch_graph.js";

// 1. Video -> GetVideoComponents -> RTXTrueHDR -> ImageFromBatch -> PreviewImage -> FilmLabEmulation -> CreateVideo -> SaveVideo
{
    const promptOutput = {
        "2": { class_type: "LoadVideo", inputs: { file: "video/ComfyUI_00084_.mp4 [output]" } },
        "3": { class_type: "GetVideoComponents", inputs: { video: ["2", 0] } },
        "6": { class_type: "RTXTrueHDR", inputs: { images: ["3", 0], contrast: 100, output_colorspace: "HDR" } },
        "7": { class_type: "ImageFromBatch", inputs: { image: ["6", 0], batch_index: 0, length: 1 } },
        "8": { class_type: "PreviewImage", inputs: { images: ["7", 0] } },
        "1": { class_type: "FilmLabEmulation", inputs: { images: ["8", 0], input_space: "HDR" } },
        "4": { class_type: "CreateVideo", inputs: { images: ["1", 0], audio: ["3", 1], fps: ["3", 2] } },
        "5": { class_type: "SaveVideo", inputs: { video: ["4", 0] } },
    };

    const plan = buildSingleFrameFetchPrompt(promptOutput, "1", { supportsVideoFrameLoader: true });
    assert.ok(plan);
    assert.equal(plan.targetId, getFetchSinkId("1"));

    const out = plan.output;
    assert.equal(out["2"], undefined, "LoadVideo must be omitted");
    assert.equal(out["3"], undefined, "GetVideoComponents must be omitted");
    assert.equal(out["8"], undefined, "PreviewImage passthrough must be omitted");
    assert.equal(out["1"], undefined, "FilmLabEmulation must be omitted");
    assert.equal(out["4"], undefined, "CreateVideo must be omitted");
    assert.equal(out["5"], undefined, "SaveVideo must be omitted");
    assert.equal(out["6"], undefined, "Original RTXTrueHDR ID must not be overwritten");
    assert.equal(out["7"], undefined, "Original ImageFromBatch ID must not be overwritten");

    assert.equal(out["__fl_fetch_vframe_3"].class_type, "FilmLabLoadVideoFrame");
    assert.equal(out["__fl_fetch_vframe_3"].inputs.file, "video/ComfyUI_00084_.mp4 [output]");
    assert.equal(out["__fl_fetch_6"].class_type, "RTXTrueHDR");
    assert.deepEqual(out["__fl_fetch_6"].inputs.images, ["__fl_fetch_vframe_3", 0]);
    assert.equal(out["__fl_fetch_7"].class_type, "ImageFromBatch");
    assert.deepEqual(out["__fl_fetch_7"].inputs.image, ["__fl_fetch_6", 0]);

    const sink = out[plan.targetId];
    assert.equal(sink.class_type, "FilmLabPreviewFetch");
    assert.deepEqual(sink.inputs.images, ["__fl_fetch_7", 0]);
    assert.equal(sink.inputs.input_space, "HDR");
}

// 2. Untouched KSampler -> VAEDecode -> FilmLabEmulation keeps original node IDs to reuse cache
{
    const promptOutput = {
        "10": { class_type: "KSampler", inputs: { steps: 20 } },
        "11": { class_type: "VAEDecode", inputs: { samples: ["10", 0] } },
        "12": { class_type: "FilmLabEmulation", inputs: { images: ["11", 0], input_space: "Auto (Detect)" } },
    };

    const plan = buildSingleFrameFetchPrompt(promptOutput, 12, { supportsVideoFrameLoader: true });
    assert.ok(plan);
    assert.equal(plan.targetId, "__fl_fetch_sink_12");
    assert.ok(plan.output["10"], "KSampler keeps original ID");
    assert.ok(plan.output["11"], "VAEDecode keeps original ID");
    assert.equal(plan.output["12"], undefined, "FilmLabEmulation is not executed");
    assert.deepEqual(plan.output["__fl_fetch_sink_12"].inputs.images, ["11", 0]);
}

// 3. VHS_LoadVideo gets capped to frame_load_cap: 1 under synthetic clone ID
{
    const promptOutput = {
        "20": { class_type: "VHS_LoadVideo", inputs: { video: "clip.mp4", frame_load_cap: 0 } },
        "21": { class_type: "FilmLabEmulation", inputs: { images: ["20", 0], input_space: "sRGB" } },
    };

    const plan = buildSingleFrameFetchPrompt(promptOutput, "21", { supportsVideoFrameLoader: true });
    assert.ok(plan);
    assert.equal(plan.output["20"], undefined);
    assert.equal(plan.output["__fl_fetch_20"].class_type, "VHS_LoadVideo");
    assert.equal(plan.output["__fl_fetch_20"].inputs.frame_load_cap, 1);
    assert.equal(promptOutput["20"].inputs.frame_load_cap, 0, "Input prompt must not be mutated");
    assert.deepEqual(plan.output[plan.targetId].inputs.images, ["__fl_fetch_20", 0]);
}

// 4. Direct LoadVideo -> FilmLabEmulation is rewritten to FilmLabLoadVideoFrame
{
    const promptOutput = {
        "30": { class_type: "LoadVideo", inputs: { file: "clip_direct.mp4 [output]" } },
        "31": { class_type: "FilmLabEmulation", inputs: { images: ["30", 0], input_space: "Auto (Detect)" } },
    };

    const plan = buildSingleFrameFetchPrompt(promptOutput, "31", { supportsVideoFrameLoader: true });
    assert.ok(plan);
    assert.equal(plan.output["30"], undefined);
    assert.equal(plan.output["__fl_fetch_vframe_30"].class_type, "FilmLabLoadVideoFrame");
    assert.equal(plan.output["__fl_fetch_vframe_30"].inputs.file, "clip_direct.mp4 [output]");
    assert.deepEqual(plan.output[plan.targetId].inputs.images, ["__fl_fetch_vframe_30", 0]);
}

// 5. Intermediate VIDEO node (TrimVideo) preserves VIDEO type of LoadVideo without rewriting to IMAGE
{
    const promptOutput = {
        "40": { class_type: "LoadVideo", inputs: { file: "clip.mp4 [input]" } },
        "41": { class_type: "TrimVideo", inputs: { video: ["40", 0], start_index: 0, duration: 2 } },
        "42": { class_type: "FilmLabEmulation", inputs: { images: ["41", 0], input_space: "sRGB" } },
    };

    const plan = buildSingleFrameFetchPrompt(promptOutput, "42", { supportsVideoFrameLoader: true });
    assert.ok(plan);
    assert.equal(plan.output["40"]?.class_type, "LoadVideo");
    assert.equal(plan.output["41"]?.class_type, "TrimVideo");
    assert.deepEqual(plan.output["41"].inputs.video, ["40", 0]);
    assert.deepEqual(plan.output[plan.targetId].inputs.images, ["41", 0]);
}

console.log("ALL fetch_graph.js tests passed!");
