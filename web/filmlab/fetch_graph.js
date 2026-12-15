/**
 * Pure graph builder for isolated single-frame upstream Fetch execution.
 *
 * Rewrites direct `LoadVideo` (into `FilmLabPreviewFetch`) and
 * `LoadVideo -> GetVideoComponents` (IMAGE slot 0) chains into
 * `FilmLabLoadVideoFrame` (decoding strictly frame 0 without emitting LoadVideo's
 * broken `output.images` UI event), clones any downstream rewritten nodes under
 * synthetic `__fl_fetch_*` IDs so the user's real execution cache is preserved,
 * and terminates at a `FilmLabPreviewFetch` sink without running `FilmLabEmulation`
 * or downstream `CreateVideo` / `SaveVideo` nodes.
 */

export const FETCH_SINK_PREFIX = "__fl_fetch_sink_";
export const FETCH_CLONE_PREFIX = "__fl_fetch_";
export const FETCH_VFRAME_PREFIX = "__fl_fetch_vframe_";

const PASSTHROUGH_PREVIEW_CLASSES = new Set(["PreviewImage"]);
const VHS_VIDEO_LOADER_CLASSES = new Set(["VHS_LoadVideo", "VHS_LoadVideoPath"]);

export function getFetchSinkId(nodeId) {
    return `${FETCH_SINK_PREFIX}${String(nodeId)}`;
}

function isLinkValue(val) {
    return (
        Array.isArray(val) &&
        val.length === 2 &&
        (typeof val[0] === "string" || typeof val[0] === "number") &&
        typeof val[1] === "number"
    );
}

/**
 * Build a minimal prompt subgraph & synthetic `FilmLabPreviewFetch` sink ID
 * for fetching frame 0 of `targetNodeId`'s primary `images` input.
 *
 * @param {Record<string, any>} promptOutput - Serialized `prompt.output` map from `app.graphToPrompt()`
 * @param {string|number} targetNodeId - The FilmLab node ID being fetched
 * @param {{ supportsVideoFrameLoader?: boolean }} [options]
 * @returns {{ output: Record<string, any>, targetId: string } | null}
 */
export function buildSingleFrameFetchPrompt(promptOutput, targetNodeId, options = {}) {
    if (!promptOutput || typeof promptOutput !== "object") return null;
    const targetId = String(targetNodeId);
    const targetSpec = promptOutput[targetId];
    if (!targetSpec || typeof targetSpec !== "object") return null;

    const mediaLink = targetSpec.inputs?.images;
    if (!isLinkValue(mediaLink)) return null;

    const supportsVideoFrameLoader = options.supportsVideoFrameLoader !== false;
    const fetchPrompt = {};
    const resolvedNodes = new Map();
    const visiting = new Set();

    function resolveNode(rawId) {
        const id = String(rawId);
        if (resolvedNodes.has(id)) return resolvedNodes.get(id);

        const spec = promptOutput[id];
        if (!spec || typeof spec !== "object" || visiting.has(id)) {
            return { nodeId: id, rewritten: false };
        }

        visiting.add(id);
        let result;
        try {
            const origInputs = spec.inputs && typeof spec.inputs === "object" ? spec.inputs : {};

            if (
                VHS_VIDEO_LOADER_CLASSES.has(spec.class_type) &&
                Object.prototype.hasOwnProperty.call(origInputs, "frame_load_cap")
            ) {
                const newInputs = {};
                for (const [k, v] of Object.entries(origInputs)) {
                    if (isLinkValue(v)) {
                        const dep = resolveLink(v[0], v[1], false);
                        newInputs[k] = dep.link;
                    } else {
                        newInputs[k] = v;
                    }
                }
                newInputs.frame_load_cap = 1;
                const synthId = `${FETCH_CLONE_PREFIX}${id}`;
                fetchPrompt[synthId] = {
                    class_type: spec.class_type,
                    inputs: newInputs,
                    ...(spec._meta ? { _meta: spec._meta } : {}),
                };
                result = { nodeId: synthId, rewritten: true };
            } else {
                const newInputs = {};
                let anyRewritten = false;
                for (const [k, v] of Object.entries(origInputs)) {
                    if (isLinkValue(v)) {
                        const dep = resolveLink(v[0], v[1], false);
                        newInputs[k] = dep.link;
                        if (dep.rewritten) anyRewritten = true;
                    } else {
                        newInputs[k] = v;
                    }
                }
                const emitId = anyRewritten ? `${FETCH_CLONE_PREFIX}${id}` : id;
                fetchPrompt[emitId] = {
                    class_type: spec.class_type,
                    inputs: newInputs,
                    ...(spec._meta ? { _meta: spec._meta } : {}),
                };
                result = { nodeId: emitId, rewritten: anyRewritten };
            }
        } finally {
            visiting.delete(id);
        }

        resolvedNodes.set(id, result);
        return result;
    }

    function resolveLink(rawId, rawSlot, allowDirectLoadVideoToImage = false) {
        const id = String(rawId);
        const slot = Number(rawSlot) || 0;
        const spec = promptOutput[id];
        if (!spec || typeof spec !== "object" || visiting.has(id)) {
            return { link: [id, slot], rewritten: false };
        }

        // Bypass pure PreviewImage passthroughs so we capture upstream float tensors cleanly
        if (PASSTHROUGH_PREVIEW_CLASSES.has(spec.class_type) && isLinkValue(spec.inputs?.images)) {
            visiting.add(id);
            try {
                return resolveLink(spec.inputs.images[0], spec.inputs.images[1], allowDirectLoadVideoToImage);
            } finally {
                visiting.delete(id);
            }
        }

        // Replace direct LoadVideo only at MatchType([Image, Video]) sink boundary
        if (
            allowDirectLoadVideoToImage &&
            supportsVideoFrameLoader &&
            spec.class_type === "LoadVideo" &&
            slot === 0 &&
            typeof spec.inputs?.file === "string" &&
            spec.inputs.file.trim()
        ) {
            const synthId = `${FETCH_VFRAME_PREFIX}${id}`;
            if (!fetchPrompt[synthId]) {
                fetchPrompt[synthId] = {
                    class_type: "FilmLabLoadVideoFrame",
                    inputs: { file: spec.inputs.file },
                    _meta: { title: "FilmLab Fetch Video Frame 0" },
                };
            }
            return { link: [synthId, 0], rewritten: true };
        }

        // Replace LoadVideo -> GetVideoComponents (IMAGE slot 0) with non-colliding single-frame loader
        if (
            supportsVideoFrameLoader &&
            spec.class_type === "GetVideoComponents" &&
            slot === 0 &&
            isLinkValue(spec.inputs?.video)
        ) {
            const vidSrcId = String(spec.inputs.video[0]);
            const vidSpec = promptOutput[vidSrcId];
            if (
                vidSpec?.class_type === "LoadVideo" &&
                typeof vidSpec.inputs?.file === "string" &&
                vidSpec.inputs.file.trim()
            ) {
                const synthId = `${FETCH_VFRAME_PREFIX}${id}`;
                if (!fetchPrompt[synthId]) {
                    fetchPrompt[synthId] = {
                        class_type: "FilmLabLoadVideoFrame",
                        inputs: { file: vidSpec.inputs.file },
                        _meta: { title: "FilmLab Fetch Video Frame 0" },
                    };
                }
                return { link: [synthId, 0], rewritten: true };
            }
        }

        const resolved = resolveNode(id);
        return { link: [resolved.nodeId, slot], rewritten: resolved.rewritten };
    }

    const resolvedMedia = resolveLink(mediaLink[0], mediaLink[1], true);
    const fetchSinkId = getFetchSinkId(targetId);

    fetchPrompt[fetchSinkId] = {
        class_type: "FilmLabPreviewFetch",
        inputs: {
            images: resolvedMedia.link,
            input_space: targetSpec.inputs?.input_space || "Auto (Detect)",
        },
        _meta: { title: "FilmLab Preview Fetch" },
    };

    return { output: fetchPrompt, targetId: fetchSinkId };
}
