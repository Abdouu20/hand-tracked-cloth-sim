#version 330 core
in vec3 in_pos;
in vec3 in_normal;

uniform mat4 u_proj;
uniform mat4 u_view;

out vec3 v_world;
out vec3 v_normal;

void main() {
    v_world = in_pos;
    v_normal = normalize(in_normal);
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
