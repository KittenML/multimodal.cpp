// The Wan2.1 request limits (src/wan_settings.h): the defaults and both ends of every range pass, and each bad value is
// refused under its own field.
#include "wan_settings.h"

#include <cstdio>

int main() {
  const vc::json defaults{{"width", 832},   {"height", 480}, {"num_frames", 81},      {"fps", 16},
                          {"steps", 50},    {"seed", 84037}, {"guidance_scale", 5.0}, {"negative_prompt", ""},
                          {"flow_shift", 3.0}, {"sampler", "unipc"}};
  int failed = 0;
  const auto expect = [&](const vc::json& change, const char* field) {  // field "": accepted
    auto settings = defaults;
    settings.update(change);
    const auto error = vc::check_wan_settings(settings);
    if (std::string(field) == (error ? error.param : "") && (!error || error.http == 400)) return;
    ++failed;
    std::printf("FAIL: %s: refused field '%s', want '%s'\n", change.dump().c_str(), error.param.c_str(), field);
  };
  for (const auto* change : {"{}", R"({"width":16,"height":16})", R"({"width":1280,"height":720})", R"({"num_frames":1})",
                             R"({"num_frames":625})", R"({"fps":1})", R"({"fps":24.0})", R"({"fps":120})", R"({"steps":1})",
                             R"({"steps":250})", R"({"seed":-1})", R"({"guidance_scale":0.01})", R"({"guidance_scale":100})",
                             R"({"flow_shift":0.01})", R"({"flow_shift":20})", R"({"sampler":"euler"})"})
    expect(vc::json::parse(change), "");
  const std::pair<const char*, const char*> refused[] = {
      {R"({"width":500})", "width"},          {R"({"width":0})", "width"},           {R"({"width":832.0})", "width"},
      {R"({"height":4112})", "height"},       {R"({"width":1280,"height":736})", "width"},
      {R"({"num_frames":10})", "num_frames"}, {R"({"num_frames":629})", "num_frames"}, {R"({"num_frames":0})", "num_frames"},
      {R"({"fps":0})", "fps"},                {R"({"fps":121})", "fps"},             {R"({"fps":23.5})", "fps"},
      {R"({"steps":0})", "steps"},            {R"({"steps":251})", "steps"},         {R"({"steps":"50"})", "steps"},
      {R"({"seed":1.5})", "seed"},            {R"({"guidance_scale":0})", "guidance_scale"},
      {R"({"guidance_scale":101})", "guidance_scale"}, {R"({"flow_shift":0})", "flow_shift"},
      {R"({"flow_shift":21})", "flow_shift"}, {R"({"sampler":"ddim"})", "sampler"},  {R"({"negative_prompt":1})", "negative_prompt"}};
  for (const auto& [change, field] : refused) expect(vc::json::parse(change), field);
  return failed != 0;
}
