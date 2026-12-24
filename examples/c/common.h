/* What both examples share: create an engine and load one model. */
#include <multimodal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(int32_t status, const char* what, const mm_error* err) {
  if (status == MM_OK) return;
  fprintf(stderr, "%s failed (%d): %s\n", what, (int)status, err ? err->message : "");
  exit(1);
}

/* device: "auto" (the library's build default, which can be the CPU even in a CUDA package), "cpu", "cuda",
 * "hip" (AMD) or "metal". options: the model's own settings as a JSON object. */
static mm_model_id load_model(mm_engine** engine, const char* name, const char* pack, const char* options,
                              const char* device) {
  static const char* const devices[] = {"auto", "cuda", "hip", "cpu", "metal"}; /* mm_device_kind order */
  mm_engine_config config = {0};
  mm_model_desc model = {0};
  mm_model_id id = 0;
  mm_error err = {0};
  int kind = 0;
  while (kind < 5 && strcmp(device, devices[kind])) ++kind;
  if (kind == 5) {
    fprintf(stderr, "unknown device %s: use auto, cpu, cuda, hip or metal\n", device);
    exit(1);
  }
  config.struct_size = sizeof config; /* every struct passed in says how big it is */
  config.abi_version = MM_ABI_VERSION;
  config.device_kind = kind;
  config.lanes_json = MM_LANES_JSON; /* which code runs each model on each device */
  check(mm_engine_create(&config, engine, &err), "mm_engine_create", &err);
  model.struct_size = sizeof model;
  model.name = name;
  model.pack = pack;
  model.options_json = options;
  check(mm_model_load(*engine, &model, &id, &err), "mm_model_load", &err);
  return id;
}
