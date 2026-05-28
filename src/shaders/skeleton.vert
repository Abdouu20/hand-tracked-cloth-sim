#version 330 core
in vec2 in_uv;  // normalized image coords (0..1), same space as the webcam texture

uniform float u_point_size;

void main() {
    // Map image space to screen NDC identically to the background quad's UVs,
    // so the skeleton lands exactly on the webcam hand.
    gl_Position = vec4(in_uv.x * 2.0 - 1.0, 1.0 - in_uv.y * 2.0, 0.0, 1.0);
    gl_PointSize = u_point_size;
}
