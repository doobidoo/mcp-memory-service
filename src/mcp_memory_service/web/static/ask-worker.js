/**
 * Runs the Ask tab's language model (WebLLM) away from the page.
 *
 * A worker has no access to localStorage or to the page, so the library never
 * sees the dashboard's credentials. Library, model and WebAssembly all come from
 * this server, see ask_model.py; this file is also the only one whose response
 * allows WebAssembly (web/app.py).
 */
import { MLCEngine } from '../ask-model/web-llm.js';

const BASE = new URL('../ask-model/', self.location.href).href;
const MODEL_ID = 'ask';
let engine = null;

const handlers = {
    async load({ contextTokens }) {
        engine = new MLCEngine({
            appConfig: {
                model_list: [{
                    model_id: MODEL_ID,
                    model: `${BASE}model/resolve/main/`, // WebLLM appends "resolve/main/" to any other path
                    model_lib: `${BASE}model.wasm`,
                }],
            },
            initProgressCallback: ({ progress }) => postMessage({ type: 'progress', progress }),
        });
        await engine.reload(MODEL_ID, { context_window_size: contextTokens });
    },

    async chat({ request }, id) {
        const stream = await engine.chat.completions.create({
            ...request, stream: true, extra_body: { enable_thinking: false },
        });
        let text = '';
        for await (const chunk of stream) {
            const delta = chunk.choices[0]?.delta?.content;
            if (!delta) continue;
            text += delta;
            postMessage({ id, type: 'delta', delta });
        }
        return text;
    },

    interrupt: () => engine?.interruptGenerate(),
};

self.onmessage = async ({ data: { id, type, ...args } }) => {
    try {
        postMessage({ id, type: 'done', result: await handlers[type](args, id) });
    } catch (error) {
        postMessage({ id, type: 'error', message: String(error?.message ?? error) });
    }
};
