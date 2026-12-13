let _app = null;
let _api = null;

export function setComfyRuntime({ app, api }) {
    _app = app;
    _api = api;
}

export function getApp() {
    if (!_app) {
        throw new Error("FilmLab ComfyUI runtime not initialized: app is missing");
    }
    return _app;
}

export function getApi() {
    if (!_api) {
        throw new Error("FilmLab ComfyUI runtime not initialized: api is missing");
    }
    return _api;
}
