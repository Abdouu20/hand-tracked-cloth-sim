#version 330 core
in vec3 v_world;
in vec3 v_normal;

uniform vec3 u_camera_pos;
uniform float u_time;
uniform vec3 u_tint;       // per-fabric color tint
uniform float u_metallic;  // 0 = matte fabric, 1 = shiny film

out vec4 frag_color;

vec3 hsv2rgb(vec3 c) {
    vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_camera_pos - v_world);
    if (!gl_FrontFacing) N = -N;

    float NdotV = clamp(dot(N, V), 0.0, 1.0);

    float F0 = 0.04;
    float F = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);

    // Thin-film-like iridescence: hue depends on view angle, position, and time.
    float hue = fract(NdotV * 0.7 + u_time * 0.08 + v_world.x * 0.35 + v_world.y * 0.2);
    vec3 irid = hsv2rgb(vec3(hue, 0.75, 1.0));

    vec3 base = mix(u_tint * 0.5, u_tint, NdotV);

    vec3 L = normalize(vec3(0.4, 0.8, 0.6));
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0);

    // u_metallic scales how much iridescence + specular shows (film vs matte fabric).
    vec3 color = base * 0.6
               + irid * (0.5 + 0.5 * F) * u_metallic
               + vec3(1.0) * spec * (0.6 + F) * u_metallic;
    float alpha = mix(0.7, 0.95, F);
    frag_color = vec4(color, alpha);
}
