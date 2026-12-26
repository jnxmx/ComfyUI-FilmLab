/** 5-stage grading deck builder and control factory for FilmLab Studio 2.0. */

import {
    GLOBAL_PARAM_NAMES,
    PARAM_SPECS,
    STUDIO_COLUMNS,
    getControlDependencyHint,
} from "./constants.js";
import { PARAM_TOOLTIPS } from "./tooltips.js";
import {
    createAccessibleSwitch,
    createProPickerCard,
    createProSeedControl,
    createProSegmentedControl,
    createProSliderControl,
    createProToggleChip,
    isDefaultApprox,
} from "./studio_controls.js";
import { makeBtn, makeEl } from "./studio_viewport.js";

function createControlBuilder({
    getVal,
    getWidget,
    actions,
    pickerThumbs,
    galleryCtrl,
    historyCtrl,
    tooltipCtrl,
    syncAllControls,
    scheduleFsRefresh,
    getHint,
    onAfterControl,
}) {
    const setVal = (name, value) => actions.setWidgetValue(name, value);
    return function buildControl(spec) {
        const tooltip = PARAM_TOOLTIPS[spec.name];
        const enrichedSpec = { ...spec, tooltip };
        if (spec.kind === "picker") {
            return createProPickerCard({
                spec: enrichedSpec,
                getVal,
                getOptionsCount: (n) => getWidget(n)?.options?.values?.length ?? PARAM_SPECS[n]?.options?.length,
                getThumb: (n) => pickerThumbs.get(n),
                isGalleryOpen: (n) => galleryCtrl.getActiveField() === n,
                onOpen: (n) => { galleryCtrl.open(n); syncAllControls(); },
                getHint,
                tooltipCtrl,
            });
        }
        if (spec.kind === "match_stock_grain") {
            return createProToggleChip({
                name: "_match_stock_grain",
                label: "Match Stock Grain (ISO)",
                isOn: () => actions.getMatchStockGrain(),
                onToggle: (next) => {
                    actions.setMatchStockGrain(next);
                    historyCtrl.record();
                    syncAllControls();
                    scheduleFsRefresh(20);
                },
                tooltip: PARAM_TOOLTIPS._match_stock_grain,
                tooltipCtrl,
            });
        }
        if (spec.kind === "bool") {
            return createProToggleChip({
                name: spec.name,
                label: spec.label || spec.name,
                isOn: () => Boolean(getVal(spec.name)),
                onToggle: (next) => {
                    setVal(spec.name, next);
                    historyCtrl.record();
                    syncAllControls();
                    scheduleFsRefresh(20);
                },
                tooltip,
                tooltipCtrl,
            });
        }
        if (spec.kind === "segmented") {
            return createProSegmentedControl({
                spec: enrichedSpec, getVal, setVal, getHint, historyCtrl, onAfterChange: onAfterControl, tooltipCtrl,
            });
        }
        if (spec.kind === "seed") {
            return createProSeedControl({
                spec: enrichedSpec, getVal, setVal, historyCtrl, onAfterChange: onAfterControl, tooltipCtrl,
            });
        }
        if (spec.kind === "slider") {
            return createProSliderControl({
                spec: enrichedSpec, getVal, setVal, getHint, historyCtrl, onAfterChange: onAfterControl, tooltipCtrl,
            });
        }
        return null;
    };
}

export function buildStudioDeck({
    deck,
    state,
    actions,
    getVal,
    getWidget,
    pickerThumbs,
    galleryCtrl,
    historyCtrl,
    tooltipCtrl,
    colAdvOpen,
    getGlobalAdv,
    getActiveFilter,
    controlRecords,
    columnSyncers,
    syncAllControls,
    syncHeader,
    scheduleFsRefresh,
}) {
    const getHint = (name) => getControlDependencyHint(name, getVal, { previewMotion: state.previewMotion });
    const onAfterControl = ({ refresh = true, delayMs = 40, syncAll = false } = {}) => {
        if (syncAll) syncAllControls();
        else {
            for (const fn of columnSyncers) fn();
            syncHeader();
        }
        if (refresh) scheduleFsRefresh(delayMs);
    };
    const buildControl = createControlBuilder({
        getVal, getWidget, actions, pickerThumbs, galleryCtrl, historyCtrl,
        tooltipCtrl, syncAllControls, scheduleFsRefresh, getHint, onAfterControl,
    });

    deck.textContent = "";
    controlRecords.length = 0;
    columnSyncers.length = 0;

    for (const colDef of STUDIO_COLUMNS) {
        const colEl = makeEl("div", "fl-col");
        colEl.setAttribute("data-col-id", colDef.id);

        const hdr = makeEl("div", "fl-col-hdr");
        const titleWrap = makeEl("div", "fl-col-title-wrap");
        const modBadge = makeEl("span", "fl-stage-mod-badge", "0");
        titleWrap.append(
            makeEl("span", "fl-stage-num", colDef.stage || ""),
            makeEl("span", "fl-col-title", colDef.title),
            modBadge
        );

        const rightHdr = makeEl("div", "fl-col-hdr-right");
        const resetStageBtn = makeBtn("fl-stage-reset-btn", "↺", {
            "data-stage-reset": colDef.id,
            "aria-label": `Reset ${colDef.title}`,
        });
        tooltipCtrl.attach(resetStageBtn, PARAM_TOOLTIPS.stage_reset);
        resetStageBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            actions.resetStageDefaults?.(colDef.id);
            historyCtrl.record();
            syncAllControls();
            scheduleFsRefresh(15);
        });
        rightHdr.appendChild(resetStageBtn);

        let advBtn = null;
        if (colDef.advanced.length) {
            advBtn = makeBtn("fl-adv-col-btn", "Adv ▾");
            advBtn.addEventListener("click", (ev) => {
                ev.stopPropagation();
                if (colAdvOpen.has(colDef.id)) colAdvOpen.delete(colDef.id);
                else colAdvOpen.add(colDef.id);
                syncAllControls();
            });
            rightHdr.appendChild(advBtn);
        }

        let stageSwitch = null;
        if (colDef.toggle) {
            stageSwitch = createAccessibleSwitch({
                checked: Boolean(getVal(colDef.toggle)),
                label: `Toggle ${colDef.title}`,
                name: colDef.toggle,
                onChange: (next) => {
                    actions.setWidgetValue(colDef.toggle, next);
                    historyCtrl.record();
                    syncAllControls();
                    scheduleFsRefresh(20);
                },
            });
            tooltipCtrl.attach(stageSwitch.element, PARAM_TOOLTIPS[colDef.toggle]);
            rightHdr.appendChild(stageSwitch.element);
        }

        hdr.append(titleWrap, rightHdr);
        const bypassBanner = makeEl("div", "fl-stage-bypass-banner", "STAGE BYPASSED");
        const scroll = makeEl("div", "fl-col-scroll");
        const basicRows = [];
        for (const spec of colDef.basic) {
            const ctrl = buildControl(spec);
            if (!ctrl) continue;
            if (GLOBAL_PARAM_NAMES.has(spec.name)) ctrl.element.setAttribute("data-global", "true");
            controlRecords.push(ctrl);
            basicRows.push(ctrl);
            scroll.appendChild(ctrl.element);
        }

        const advSection = makeEl("div", "fl-adv-drawer");
        advSection.appendChild(makeEl("div", "fl-adv-banner", "Lab / Advanced"));
        const advRows = [];
        for (const spec of colDef.advanced) {
            const ctrl = buildControl(spec);
            if (!ctrl) continue;
            if (GLOBAL_PARAM_NAMES.has(spec.name)) ctrl.element.setAttribute("data-global", "true");
            controlRecords.push(ctrl);
            advRows.push(ctrl);
            advSection.appendChild(ctrl.element);
        }
        if (advRows.length) scroll.appendChild(advSection);

        const stageParamNames = [...colDef.basic, ...colDef.advanced]
            .map((s) => s.name)
            .filter((n) => !n.startsWith("_"));

        columnSyncers.push(() => {
            const toggleKey = colDef.toggle || colDef.dimWith;
            const enabled = toggleKey ? Boolean(getVal(toggleKey)) : true;
            stageSwitch?.setChecked(enabled);
            colEl.classList.toggle("stage-off", !enabled);

            const q = getActiveFilter().trim().toLowerCase();
            const hasAdvMatch = q
                ? advRows.some((r) => `${r.element.dataset.label || ""} ${r.name}`.toLowerCase().includes(q))
                : false;
            const hasAnyMatch = q
                ? [...basicRows, ...advRows].some((r) => `${r.element.dataset.label || ""} ${r.name}`.toLowerCase().includes(q))
                : true;
            colEl.style.display = q && !hasAnyMatch ? "none" : "";

            const isAdvShown = Boolean(getGlobalAdv() || colAdvOpen.has(colDef.id) || hasAdvMatch);
            advSection.classList.toggle("open", isAdvShown);
            if (advBtn) {
                advBtn.classList.toggle("open", isAdvShown);
                advBtn.textContent = isAdvShown ? "Adv ▴" : "Adv ▾";
            }

            let modCount = 0;
            for (const pn of stageParamNames) {
                if (!isDefaultApprox(pn, getVal(pn))) modCount += 1;
            }
            modBadge.textContent = String(modCount);
            modBadge.classList.toggle("visible", modCount > 0);
        });

        colEl.append(hdr, bypassBanner, scroll);
        deck.appendChild(colEl);
    }
}
