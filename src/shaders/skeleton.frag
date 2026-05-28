#version 330 core
uniform vec3 u_color;
uniform int u_is_point;

out vec4 frag_color;

void main() {
    if (u_is_point == 1) {
        // Round, soft-edged joints.
        vec2 c = gl_PointCoord - vec2(0.5);
        float d = length(c);
        if (d > 0.5) discard;
        float a = smoothstep(0.5, 0.15, d);
        frag_color = vec4(u_color, a);
    } else {
        frag_color = vec4(u_color, 0.9);
    }
}
