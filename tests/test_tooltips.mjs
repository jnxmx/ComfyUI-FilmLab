import assert from "node:assert/strict";
import test from "node:test";

import { STUDIO_COLUMNS } from "../web/filmlab/constants.js";
import { PARAM_TOOLTIPS } from "../web/filmlab/tooltips.js";

test("PARAM_TOOLTIPS covers every Studio control, toggle, and topbar action", () => {
    const requiredKeys = [
        "input_space",
        "output_space",
        "mode_toggle",
        "bypass_toggle",
        "adv_toggle",
        "reset_btn",
        "fetch_btn",
    ];
    for (const col of STUDIO_COLUMNS) {
        if (col.toggle) requiredKeys.push(col.toggle);
        for (const item of [...col.basic, ...col.advanced]) {
            requiredKeys.push(item.name);
        }
    }
    const missing = requiredKeys.filter((k) => {
        const spec = PARAM_TOOLTIPS[k];
        return !spec || !spec.title?.trim() || !spec.summary?.trim();
    });
    assert.deepEqual(missing, [], `Missing or incomplete tooltips: ${missing.join(", ")}`);
    console.log(`ALL tooltips.js tests passed! (${requiredKeys.length} controls covered)`);
});
