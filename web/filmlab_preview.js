import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { TARGET_NODES } from "./filmlab/constants.js";
import { setComfyRuntime } from "./filmlab/runtime.js";
import { attachFilmLabNode, collectUpstreamNodeIds } from "./filmlab/node_bridge.js";

setComfyRuntime({ app, api });

app.registerExtension({
    name: "ComfyUI.FilmLab.LivePreview",
    async setup() {
        api.addEventListener("executed", (event) => {
            const detail = event?.detail;
            const execId = detail?.node != null ? String(detail.node) : null;
            if (!execId || !app.graph?._nodes) return;

            for (const node of app.graph._nodes) {
                if (!node || !TARGET_NODES.has(node.comfyClass || node.type)) continue;
                if (execId === String(node.id)) {
                    node._filmlabOnExecutedOutput?.(detail?.output);
                    continue;
                }
                const ancestors = collectUpstreamNodeIds(node);
                if (ancestors.has(Number(execId)) || ancestors.has(execId)) {
                    node._filmlabInvalidateInputCache?.();
                    node._filmlabScheduleRefresh?.(40);
                }
            }
        });
    },
    async nodeCreated(node) {
        const clsName = node.comfyClass || node.type;
        if (TARGET_NODES.has(clsName)) {
            attachFilmLabNode(node);
        }
    },
});
