import { defineConfig } from "vite";
import { resolve } from "node:path";

const artifactRoot = process.env.BADBOB_BUILD_DIR;

export default defineConfig({
    base: "./",
    cacheDir: artifactRoot ? resolve(artifactRoot, "vite-cache") : "node_modules/.vite",
    resolve: { conditions: ["onnxruntime-web-use-extern-wasm"] },
    worker: {
        format: "es",
    },
    build: {
        target: "es2022",
        outDir: artifactRoot ? resolve(artifactRoot, "dist") : "dist",
        emptyOutDir: true,
        assetsInlineLimit: 0,
    },
});
