// The Cloud invite form: nothing leaves before Submit, and only {"accepted":true} with status 200 counts.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";

const source = readFileSync(new URL("../../tools/multimodal/ui/app.js", import.meta.url), "utf8");
const marker = "// Never include a prompt, recording, model choice or API key in an invite request.";
assert(source.includes(marker));
const block = source.slice(source.indexOf(marker));

function page(waitlist, reply) {
  const element = () => ({
    hidden: false, disabled: false, readOnly: false, open: false, value: "", textContent: "", listeners: {},
    addEventListener(type, run) { this.listeners[type] = run; }, setAttribute() {}, focus() {},
  });
  const parts = Object.fromEntries(["dialog", "form", "done", "note", "heading", "email", "useCase", "submit", "error", "close"]
    .map(name => [name, element()]));
  const {dialog, form, email, useCase, submit} = parts;
  dialog.querySelector = selector => selector === "form" ? form : parts.heading;
  dialog.showModal = () => { dialog.open = true; };
  dialog.close = () => { dialog.open = false; };
  form.querySelector = selector => ({input: email, textarea: useCase, button: submit})[selector];
  form.reportValidity = () => true;
  form.reset = () => { email.value = useCase.value = ""; };
  const ids = {"#access-dialog": dialog, "#access-done": parts.done, "#access-note": parts.note,
    "#access-heading": parts.heading, "#access-error": parts.error, "#access-close": parts.close};
  const document = element(), saved = new Map(), sent = [];
  const fetch = async (url, options) => { sent.push([url, options]); return reply(); };
  new Function("document", "$", "S", "t", "store", "fetch", block)(
    document, selector => ids[selector] ?? null, {computer: {waitlist}}, key => key, saved, fetch);
  document.listeners.click({target: {closest: () => true}});
  const send = () => form.listeners.submit({preventDefault() {}});
  return {...parts, sent, saved, send};
}
const answer = (status, body) => () => ({status, json: async () => JSON.parse(body)});

// Without a configured endpoint the dialog only says that access is coming.
{
  const p = page(undefined, answer(200, '{"accepted":true}'));
  assert(p.form.hidden);
  assert.equal(p.heading.textContent, "Cloud access is coming soon");
  await p.send();
  assert.equal(p.sent.length, 0);
}

const url = "http://127.0.0.1:9/v1/waitlist";
for (const reply of [() => { throw new TypeError("offline"); }, answer(400, "{}"), answer(429, "{}"), answer(500, '{"accepted":true}'),
  answer(201, '{"accepted":true}'), answer(200, "<html>"), answer(200, "null"), answer(200, '{"accepted":"true"}')]) {
  const p = page(url, reply);
  p.email.value = "dummy@example.org";
  assert.equal(p.sent.length, 0);
  await p.send();
  assert.equal(p.sent.length, 1);
  assert(!p.error.hidden && !p.form.hidden && !p.submit.disabled && p.saved.size === 0);
  assert.equal(p.email.value, "dummy@example.org");
}

// Without the internet the form says so, and keeps what was typed for the next try.
for (const [onLine, text] of [[false, "You’re offline. Connect to the internet and try again."], [true, "We couldn’t confirm your request. Please try again."]]) {
  Object.defineProperty(globalThis, "navigator", {value: {onLine}, configurable: true});
  const p = page(url, () => { throw new TypeError("offline"); });
  p.email.value = "dummy@example.org";
  await p.send();
  assert.equal(p.error.textContent, text);
  assert.equal(p.email.value, "dummy@example.org");
}

{
  const p = page(url, answer(200, '{"accepted":true}'));
  p.email.value = " Dummy@example.org ";
  p.useCase.value = "long interviews";
  await p.send();
  const [[to, options]] = p.sent;
  assert.equal(to, url);
  assert.deepEqual(JSON.parse(options.body), {email: "Dummy@example.org", use_case: "long interviews"});
  assert.equal(options.credentials, "omit");
  assert.equal(options.referrerPolicy, "no-referrer");
  assert(p.form.hidden && p.email.value === "" && p.saved.size === 1);
  assert.equal(p.heading.textContent, "You’re on the waitlist");
}
