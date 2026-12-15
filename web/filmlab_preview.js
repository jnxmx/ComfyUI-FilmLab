import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { TARGET_NODES } from "./filmlab/constants.js";
import { setComfyRuntime } from "./filmlab/runtime.js";
import { attachFilmLabNode, collectUpstreamNodeIds } from "./filmlab/node_bridge.js";

setComfyRuntime({ app, api });

app.registerExtension({
    name: "ComfyUI.FilmLab.LivePreview",
    async setup() {
        function forEachTargetNode(fn) {
            if (!app.graph?._nodes) return;
            for (const node of app.graph._nodes) {
                if (!node || !TARGET_NODES.has(node.comfyClass || node.type)) continue;
                fn(node);
            }
        }

        api.addEventListener("executed", (event) => {
            const detail = event?.detail;
            const execId = detail?.node != null ? String(detail.node) : null;
            if (!execId) return;
            const promptId = detail?.prompt_id || null;

            forEachTargetNode((node) => {
                if (
                    execId === String(node.id) ||
                    (node._filmlabFetchNodeId && execId === node._filmlabFetchNodeId)
                ) {
                    node._filmlabOnExecutedOutput?.(detail?.output, promptId);
                    return;
                }
                const ancestors = collectUpstreamNodeIds(node);
                if (ancestors.has(Number(execId)) || ancestors.has(execId)) {
                    node._filmlabOnAncestorExecuted?.(promptId);
                }
            });
        });

        api.addEventListener("execution_success", (event) => {
            const promptId = event?.detail?.prompt_id || null;
            forEachTargetNode((node) => node._filmlabOnExecutionComplete?.(promptId, false));
        });
        api.addEventListener("execution_cached", (event) => {
            const promptId = event?.detail?.prompt_id || null;
            const cachedNodes = Array.isArray(event?.detail?.nodes) ? new Set(event.detail.nodes.map(String)) : null;
            if (!cachedNodes || cachedNodes.size === 0) return;
            forEachTargetNode((node) => {
                if (
                    cachedNodes.has(String(node.id)) ||
                    (node._filmlabFetchNodeId && cachedNodes.has(node._filmlabFetchNodeId))
                ) {
                    node._filmlabOnExecutionComplete?.(promptId, false);
                }
            });
        });
        for (const errEv of ["execution_error", "execution_interrupted"]) {
            api.addEventListener(errEv, (event) => {
                const promptId = event?.detail?.prompt_id || null;
                forEachTargetNode((node) => node._filmlabOnExecutionComplete?.(promptId, true));
            });
        }
    },
    async nodeCreated(node) {
        const clsName = node.comfyClass || node.type;
        if (TARGET_NODES.has(clsName)) {
            attachFilmLabNode(node);
        }
    },
});
