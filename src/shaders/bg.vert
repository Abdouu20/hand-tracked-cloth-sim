#version 330 core
in vec2 in_pos;
out vec2 v_uv;

void main() {
    gl_Position = vec4(in_pos, 0.999, 1.0);  // push to back of depth range
    v_uv = vec2((in_pos.x + 1.0) * 0.5, 1.0 - (in_pos.y + 1.0) * 0.5);
}
