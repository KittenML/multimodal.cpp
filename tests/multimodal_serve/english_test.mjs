// Data URLs cannot resolve relative imports. Use English for page snippets and modules in these tests, and cast.js as it is.
import {readFileSync} from "node:fs";

export const t = (key, ...values) => key.replace(/\{(\d+)\}/g, (_, i) => values[i]);
globalThis.t = t; // also visible to snippets loaded with new Function
export const englishSource = name => readFileSync(new URL(`../../tools/multimodal/ui/${name}.js`, import.meta.url), "utf8")
  .replace(/^import \{t\} from "\.\/i18n\.js";$/m, "")
  .replace('from "./cast.js"', () => `from "data:text/javascript,${encodeURIComponent(englishSource("cast"))}"`);
