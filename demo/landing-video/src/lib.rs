//! Forge landing-page demo: one simulated `forge chat` turn, drawn as a workbench.
//!
//! A developer asks where the step limit stops a turn. The request travels to a
//! model provider (outside Forge), the returned tool call makes Forge search the
//! workspace with `search_text`, the result goes back to the provider, and the
//! streamed answer lands in the terminal. The turn is then saved as a session and
//! resumed with `--continue`. Every terminal string below is copied from the real
//! CLI (`src/forge_agent/cli.py`) or the real tool output format; numbers in the
//! usage line are illustrative.

use fframes::{
    AudioMap, Color, Duration, FFramesContext, FontQuery, Frame, Svgr, Transform, Video,
    animation::Easing, include_media_dir,
};

// Every file of `media/` is embedded into the binary. Fonts are used by family name.
include_media_dir!(pub struct ForgeLandingVideoMedia, "media");

pub const WIDTH: usize = 1920;
pub const HEIGHT: usize = 1080;

const SANS: &str = "IBM Plex Sans";
const MONO: &str = "IBM Plex Mono";

const BENCH: &str = "#26221E"; // graphite workbench
const PAPER: &str = "#F3EDE0"; // warm off-white terminal
const PAPER_SHADE: &str = "#E6DDC9"; // terminal header strip
const INK: &str = "#2B251B";
const INK_DIM: &str = "#6F6450";
const AMBER: &str = "#C77400"; // the one signal colour, on paper
const AMBER_LIT: &str = "#E39A26"; // same signal, on graphite
const CARD: &str = "#2F2A22";
const CARD_LINE: &str = "#5A5342";
const CARD_TEXT: &str = "#EDE7DA";
const CARD_DIM: &str = "#A99E88";

const QUESTION: &str = "Where does Forge stop a turn at the step limit?";
const ANSWER_1: &str = "In runtime/loop.py the loop stops when step == max_steps";
const ANSWER_2: &str = "after running tool calls. The turn ends as max_steps.";

const MARGIN: f32 = 160.0;
const TERM_X: f32 = 160.0;
const TERM_Y: f32 = 216.0;
const TERM_W: f32 = 1000.0;
const TERM_H: f32 = 724.0;
const TEXT_X: f32 = 204.0;
const RAIL_X: f32 = 1264.0;
const RAIL_W: f32 = 496.0;
const CARD_X: f32 = RAIL_X + 32.0;



fn blink(t: f32) -> f32 {
    if (t * 1.4).fract() < 0.55 { 1.0 } else { 0.12 }
}

pub struct ForgeLandingVideoVideo<'a> {
    pub media: &'a ForgeLandingVideoMedia,
    pub title: String,
}

impl<'a> ForgeLandingVideoVideo<'a> {
    pub fn new(media: &'a ForgeLandingVideoMedia, title: &str) -> Self {
        Self { media, title: title.to_owned() }
    }

    fn text_w<'b>(
        &'b self,
        frame: &mut Frame,
        ctx: &FFramesContext<'b, '_>,
        family: &str,
        size: usize,
        weight: u16,
        s: &'b str,
    ) -> f32 {
        let font = FontQuery { family, size, weight, ..Default::default() };
        frame.text_width(ctx, font, s).map(|w| w as f32).unwrap_or(0.0)
    }
}

impl std::fmt::Debug for ForgeLandingVideoVideo<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForgeLandingVideoVideo").field("title", &self.title).finish()
    }
}

impl Video for ForgeLandingVideoVideo<'_> {
    const FPS: usize = 30;
    const WIDTH: usize = WIDTH;
    const HEIGHT: usize = HEIGHT;
    const BACKGROUND_COLOR: Color = Color::hex("#26221E");

    fn duration(&self) -> Duration<'_> {
        Duration::Seconds(14.0)
    }

    fn audio(&self) -> AudioMap<'_> {
        AudioMap::none()
    }

    fn render_frame<'a>(&'a self, mut frame: Frame, ctx: &FFramesContext<'a, '_>) -> Svgr<'a> {
        let t = frame.seconds();
        // --- typed question (1.1s, ~31ms/char) ---
        let qcount = if t < 1.1 {
            0
        } else {
            (((t - 1.1) / 0.031).floor() as usize).min(QUESTION.len())
        };
        let question: String = QUESTION[..qcount].to_owned();
        // "You: " is 5 monospace advances; text_width undershoots by two advances
        // (verified against frame crops), compensated at the cursor rects below.
        let you_w = 28.0 * 0.6 * 5.0;
        let q_end_x = TEXT_X + you_w + self.text_w(&mut frame, ctx, MONO, 28, 500, &QUESTION[..qcount]);
        let q_cursor_opacity = if qcount < QUESTION.len() { 1.0 } else { blink(t) };

        // --- streamed answer (8.25s, character deltas like chat streaming) ---
        let total_chars = ANSWER_1.len() + ANSWER_2.len();
        let shown = if t < 8.25 {
            0
        } else {
            (((t - 8.25) / 0.0108).floor() as usize).min(total_chars)
        };
        let line1: String = ANSWER_1[..shown.min(ANSWER_1.len())].to_owned();
        let line2: String = ANSWER_2[..shown.saturating_sub(ANSWER_1.len())].to_owned();
        let a1_end_x = TEXT_X + self.text_w(&mut frame, ctx, SANS, 30, 500, &ANSWER_1[..shown.min(ANSWER_1.len())]);
        let a2_end_x = TEXT_X + self.text_w(&mut frame, ctx, SANS, 30, 500, &ANSWER_2[..shown.saturating_sub(ANSWER_1.len())]);
        let streaming = shown < total_chars && t >= 8.25;
        let answer_cursor_x = if shown <= ANSWER_1.len() { a1_end_x } else { a2_end_x };
        let answer_cursor_y = if shown <= ANSWER_1.len() { 612.0 } else { 658.0 };
        let answer_cursor_opacity = if shown == 0 {
            0.0
        } else if streaming {
            1.0
        } else {
            blink(t)
        };

        // --- provider "thinking" squares: active during the two model steps ---
        let step1 = (t > 3.35 && t < 4.2) as u8 as f32;
        let step2 = (t > 7.85 && t < 9.5) as u8 as f32;
        let thinking = step1.max(step2);
        let dot = |i: f32| -> f32 {
            thinking * (0.3 + 0.7 * (((t * 3.2) - i * 0.85).sin() * 0.5 + 0.5))
        };

        fframes::svgr!(
            <svg xmlns="http://www.w3.org/2000/svg" viewBox={format!("0 0 {WIDTH} {HEIGHT}")} width={WIDTH} height={HEIGHT}>
                <rect width={WIDTH} height={HEIGHT} fill={BENCH} />

                // faint ruled bench lines behind everything (static, cached)
                <g stroke="#322D26" stroke-width="1">
                    <line x1={MARGIN} y1="216" x2="1760" y2="216" />
                    <line x1={MARGIN} y1="940" x2="1760" y2="940" />
                </g>

                // ---- header: wordmark and the discreet pre-alpha chip ----
                <g transform={frame.animate(fframes::timeline!(
                    at 0.0, animate Transform::translate(0, 18) => Transform::translate(0, 0),
                        Easing::Spring { mass: 1.0, stiffness: 170.0, damping: 21.0 },
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 0.0 => 0.45, animate 0.45 => 1.0, Easing::EaseOut,
                ))}>
                    <rect x={MARGIN} y="92" width="52" height="8" fill={AMBER_LIT} />
                    <text x={MARGIN} y="162" font-family={SANS} font-size="72" font-weight="600" fill={PAPER}>
                        "Forge"
                    </text>
                    <text x={MARGIN + 2.0} y="200" font-family={SANS} font-size="28" font-weight="400" fill={CARD_DIM}>
                        "open-source agent harness"
                    </text>
                </g>
                <g opacity={frame.animate(fframes::timeline!(
                    at 0.0 => 0.6, animate 0.5 => 1.0, Easing::EaseOut,
                ))}>
                    <rect x="1590" y="96" width="170" height="46" rx="23" fill="none" stroke="#6B6353" stroke-width="2" />
                    <text x="1675" y="128" font-family={MONO} font-size="28" font-weight="500" fill="#CFC6B2" text-anchor="middle">
                        "pre-alpha"
                    </text>
                </g>

                // ---- connector spine between terminal and rail ----
                <path d="M1160 300 H1264 M1160 540 H1264 M1160 866 H1264 M1212 300 V866"
                    fill="none" stroke={CARD_LINE} stroke-width="2" stroke-dasharray="3 7" />

                // ---- packets travelling the spine ----
                <g transform={frame.animate(fframes::timeline!(
                    at 2.65 => 3.3, animate Transform::translate(1168, 294) => Transform::translate(1256, 294), Easing::EaseInOut,
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 2.65 => 2.85, animate 0.0 => 1.0, Easing::EaseOut,
                    at 3.1 => 3.3, animate 1.0 => 0.0, Easing::EaseIn,
                ))}>
                    <rect x="0" y="0" width="13" height="13" rx="3" fill={AMBER_LIT} />
                </g>
                <g transform={frame.animate(fframes::timeline!(
                    at 4.2 => 4.8, animate Transform::translate(1256, 294) => Transform::translate(1168, 294), Easing::EaseInOut,
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 4.2 => 4.4, animate 0.0 => 1.0, Easing::EaseOut,
                    at 4.6 => 4.8, animate 1.0 => 0.0, Easing::EaseIn,
                ))}>
                    <rect x="0" y="0" width="13" height="13" rx="3" fill={AMBER_LIT} />
                </g>
                <g transform={frame.animate(fframes::timeline!(
                    at 4.95 => 5.55, animate Transform::translate(1168, 534) => Transform::translate(1256, 534), Easing::EaseInOut,
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 4.95 => 5.15, animate 0.0 => 1.0, Easing::EaseOut,
                    at 5.35 => 5.55, animate 1.0 => 0.0, Easing::EaseIn,
                ))}>
                    <rect x="0" y="0" width="13" height="13" rx="3" fill={PAPER} />
                </g>
                <g transform={frame.animate(fframes::timeline!(
                    at 6.5 => 6.9, animate Transform::translate(1256, 534) => Transform::translate(1206, 534), Easing::EaseInOut,
                    at 6.9 => 7.3, animate Transform::translate(1206, 534) => Transform::translate(1206, 294), Easing::EaseInOut,
                    at 7.3 => 7.7, animate Transform::translate(1206, 294) => Transform::translate(1256, 294), Easing::EaseInOut,
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 6.5 => 6.7, animate 0.0 => 1.0, Easing::EaseOut,
                    at 7.5 => 7.7, animate 1.0 => 0.0, Easing::EaseIn,
                ))}>
                    <rect x="0" y="0" width="13" height="13" rx="3" fill={AMBER_LIT} />
                </g>
                <g transform={frame.animate(fframes::timeline!(
                    at 9.7 => 10.3, animate Transform::translate(1168, 860) => Transform::translate(1256, 860), Easing::EaseInOut,
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 9.7 => 9.9, animate 0.0 => 1.0, Easing::EaseOut,
                    at 10.1 => 10.3, animate 1.0 => 0.0, Easing::EaseIn,
                ))}>
                    <rect x="0" y="0" width="13" height="13" rx="3" fill={PAPER} />
                </g>
                <g transform={frame.animate(fframes::timeline!(
                    at 10.9 => 11.5, animate Transform::translate(1256, 860) => Transform::translate(1168, 860), Easing::EaseInOut,
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 10.9 => 11.1, animate 0.0 => 1.0, Easing::EaseOut,
                    at 11.3 => 11.5, animate 1.0 => 0.0, Easing::EaseIn,
                ))}>
                    <rect x="0" y="0" width="13" height="13" rx="3" fill={AMBER_LIT} />
                </g>

                // ================= terminal =================
                <g transform={frame.animate(fframes::timeline!(
                    at 0.0, animate Transform::translate(0, 26) => Transform::translate(0, 0), Easing::Spring { mass: 1.0, stiffness: 170.0, damping: 21.0 },
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 0.0 => 0.5, animate 0.5 => 1.0, Easing::EaseOut,
                ))}>
                    <rect x={TERM_X} y={TERM_Y} width={TERM_W} height={TERM_H} rx="18" fill={PAPER} />
                    <path d="M178 234 a18 18 0 0 1 18 -18 h926 a18 18 0 0 1 18 18 v38 h-962 z" fill={PAPER_SHADE} />
                    <line x1={TERM_X} y1="272" x2={TERM_X + TERM_W} y2="272" stroke="#CBBFA3" stroke-width="1.5" />
                    <text x={TEXT_X} y="256" font-family={SANS} font-size="28" font-weight="600" fill={INK}>
                        "forge chat"
                    </text>
                    <text x="366" y="256" font-family={MONO} font-size="28" font-weight="400" fill={INK_DIM}>
                        "— session walkthrough"
                    </text>
                    <g fill="none" stroke="#9A8B6C" stroke-width="2.5">
                        <rect x="1088" y="236" width="14" height="14" />
                        <rect x="1114" y="236" width="14" height="14" />
                        <rect x="1140" y="236" width="14" height="14" />
                    </g>

                    <g opacity={frame.animate(fframes::timeline!(
                        at 13.6 => 14.0, animate 1.0 => 0.0, Easing::EaseIn,
                    ))}>
                        // chat banner (exact CLI wording, wrapped to terminal width)
                        <g transform={frame.animate(fframes::timeline!(
                            at 0.5 => 0.95, animate Transform::translate(0, 12) => Transform::translate(0, 0), Easing::EaseOut,
                        ))}
                        opacity={frame.animate(fframes::timeline!(
                            at 0.5 => 0.8, animate 0.0 => 1.0, Easing::EaseOut,
                        ))}>
                            <text x={TEXT_X} y="336" font-family={MONO} font-size="28" font-weight="500" fill={INK}>
                                "Forge chat. Session: walkthrough."
                            </text>
                            <text x={TEXT_X} y="380" font-family={MONO} font-size="28" font-weight="400" fill={INK_DIM}>
                                "Type /exit to quit or /reset to clear the conversation."
                            </text>
                        </g>

                        // the question, typed
                        <text x={TEXT_X} y="456" font-family={MONO} font-size="28" font-weight="600" fill={INK}>
                            "You: "
                        </text>
                        <text x={TEXT_X + you_w} y="456" font-family={MONO} font-size="28" font-weight="500" fill={INK}>
                            {question}
                        </text>
                        <rect x={q_end_x + 3.0 + 28.0 * 0.6 * 2.0} y="432" width="4" height="32" fill={AMBER} opacity={q_cursor_opacity} />

                        // tool progress on stderr (exact CLI wording)
                        <g opacity={frame.animate(fframes::timeline!(
                            at 4.85 => 5.15, animate 0.0 => 1.0, Easing::EaseOut,
                        ))}>
                            <text x={TEXT_X} y="528" font-family={MONO} font-size="28" font-weight="500" fill="#8A5310">
                                "Running search_text…"
                            </text>
                        </g>

                        // the streamed answer (stdout)
                        <text x={TEXT_X} y="612" font-family={SANS} font-size="30" font-weight="500" fill={INK}>
                            {line1}
                        </text>
                        <text x={TEXT_X} y="658" font-family={SANS} font-size="30" font-weight="500" fill={INK}>
                            {line2}
                        </text>
                        <rect x={answer_cursor_x + 4.0 + 24.0} y={answer_cursor_y - 26.0} width="4" height="34" fill={AMBER} opacity={answer_cursor_opacity} />

                        // usage line (exact CLI format, illustrative numbers)
                        <g opacity={frame.animate(fframes::timeline!(
                            at 9.55 => 9.85, animate 0.0 => 1.0, Easing::EaseOut,
                        ))}>
                            <text x={TEXT_X} y="724" font-family={MONO} font-size="28" font-weight="600" fill="#8A5310">
                                "forge: "
                            </text>
                            <text x="312" y="724" font-family={MONO} font-size="28" font-weight="400" fill={INK_DIM}>
                                "214 tokens, 1.86s"
                            </text>
                        </g>

                        // the finished turn sinks back as the session is resumed
                        <rect x="162" y="278" width="996" height="502" fill={PAPER}
                            opacity={frame.animate(fframes::timeline!(
                                at 11.0 => 11.8, animate 0.0 => 0.52, Easing::EaseInOut,
                            ))} />

                        <g opacity={frame.animate(fframes::timeline!(
                            at 11.7 => 12.0, animate 0.0 => 1.0, Easing::EaseOut,
                        ))}>
                            <text x={TEXT_X} y="812" font-family={MONO} font-size="28" font-weight="600" fill={INK}>
                                "You: "
                            </text>
                            <rect x={TEXT_X + you_w + 3.0} y="788" width="4" height="32" fill={AMBER} opacity={blink(t)} />
                        </g>
                    </g>
                </g>

                // ================= provider card =================
                <g transform={frame.animate(fframes::timeline!(
                    at 0.08, animate Transform::translate(0, 24) => Transform::translate(0, 0), Easing::Spring { mass: 1.0, stiffness: 170.0, damping: 21.0 },
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 0.08 => 0.55, animate 0.5 => 1.0, Easing::EaseOut,
                ))}>
                    <rect x={RAIL_X} y="216" width={RAIL_W} height="200" rx="16" fill={CARD} stroke={CARD_LINE} stroke-width="2" stroke-dasharray="9 7" />
                    <text x={CARD_X} y="268" font-family={MONO} font-size="28" font-weight="600" fill={CARD_TEXT}>
                        "your model provider"
                    </text>
                    <text x={CARD_X} y="310" font-family={SANS} font-size="28" font-weight="400" fill={CARD_DIM}>
                        "any OpenAI-compatible endpoint"
                    </text>
                    <g font-family={MONO} font-size="28">
                        <g opacity={frame.animate(fframes::timeline!(
                            at 2.6 => 2.85, animate 1.0 => 0.0, Easing::EaseIn,
                        ))}>
                            <text x={CARD_X} y="364" font-weight="400" fill={CARD_DIM}>"waiting for a request"</text>
                        </g>
                        <g opacity={frame.animate(fframes::timeline!(
                            at 3.35 => 3.6, animate 0.0 => 1.0, Easing::EaseOut,
                            at 4.15 => 4.4, animate 1.0 => 0.0, Easing::EaseIn,
                        ))}>
                            <text x={CARD_X} y="364" font-weight="500" fill={AMBER_LIT}>"step 1 · thinking"</text>
                        </g>
                        <g opacity={frame.animate(fframes::timeline!(
                            at 4.9 => 5.15, animate 0.0 => 1.0, Easing::EaseOut,
                            at 7.55 => 7.8, animate 1.0 => 0.0, Easing::EaseIn,
                        ))}>
                            <text x={CARD_X} y="364" font-weight="500" fill={AMBER_LIT}>"Forge runs the tool"</text>
                        </g>
                        <g opacity={frame.animate(fframes::timeline!(
                            at 7.8 => 8.05, animate 0.0 => 1.0, Easing::EaseOut,
                            at 9.5 => 9.75, animate 1.0 => 0.0, Easing::EaseIn,
                        ))}>
                            <text x={CARD_X} y="364" font-weight="500" fill={AMBER_LIT}>"step 2 · thinking"</text>
                        </g>
                        <g opacity={frame.animate(fframes::timeline!(
                            at 9.6 => 9.85, animate 0.0 => 1.0, Easing::EaseOut,
                            at 11.7 => 12.0, animate 1.0 => 0.0, Easing::EaseIn,
                        ))}>
                            <text x={CARD_X} y="364" font-weight="500" fill={CARD_TEXT}>"done"</text>
                        </g>
                        <g opacity={frame.animate(fframes::timeline!(
                            at 12.0 => 12.3, animate 0.0 => 1.0, Easing::EaseOut,
                        ))}>
                            <text x={CARD_X} y="364" font-weight="400" fill={CARD_DIM}>"waiting for a request"</text>
                        </g>
                    </g>
                    <rect x={CARD_X} y="382" width="12" height="12" fill={AMBER_LIT} opacity={dot(0.0)} />
                    <rect x={CARD_X + 22.0} y="382" width="12" height="12" fill={AMBER_LIT} opacity={dot(1.0)} />
                    <rect x={CARD_X + 44.0} y="382" width="12" height="12" fill={AMBER_LIT} opacity={dot(2.0)} />
                </g>

                // ================= workspace card =================
                <g transform={frame.animate(fframes::timeline!(
                    at 0.16, animate Transform::translate(0, 24) => Transform::translate(0, 0), Easing::Spring { mass: 1.0, stiffness: 170.0, damping: 21.0 },
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 0.16 => 0.65, animate 0.5 => 1.0, Easing::EaseOut,
                ))}>
                    <rect x={RAIL_X} y="448" width={RAIL_W} height="316" rx="16" fill={CARD} stroke={CARD_LINE} stroke-width="2" />
                    <text x={CARD_X} y="498" font-family={SANS} font-size="28" font-weight="600" fill={CARD_TEXT}>
                        "workspace"
                    </text>

                    <rect x={CARD_X - 12.0} y="516" width="440" height="42" rx="8" fill={AMBER_LIT}
                        opacity={frame.animate(fframes::timeline!(
                            at 5.4 => 5.8, animate 0.0 => 0.16, Easing::EaseOut,
                            at 6.6 => 7.0, animate 0.16 => 0.0, Easing::EaseIn,
                        ))} />
                    <g opacity={frame.animate(fframes::timeline!(
                        at 5.45 => 5.8, animate 0.45 => 1.0, Easing::EaseOut,
                    ))}>
                        <text x={CARD_X} y="548" font-family={MONO} font-size="28" font-weight="500"
                            fill={frame.animate(fframes::timeline!(
                                at 5.45 => 5.9, animate Color::hex("#CFC6B2") => Color::hex("#F7F2E6"), Easing::EaseInOut,
                            ))}>
                            "…/runtime/loop.py"
                        </text>
                    </g>
                    <g opacity={frame.animate(fframes::timeline!(
                        at 5.65 => 6.0, animate 0.45 => 1.0, Easing::EaseOut,
                    ))}>
                        <text x={CARD_X} y="592" font-family={MONO} font-size="28" font-weight="400" fill="#CFC6B2">
                            "…/runtime/agent.py"
                        </text>
                    </g>
                    <g opacity={frame.animate(fframes::timeline!(
                        at 5.85 => 6.2, animate 0.45 => 1.0, Easing::EaseOut,
                    ))}>
                        <text x={CARD_X} y="636" font-family={MONO} font-size="28" font-weight="400" fill="#CFC6B2">
                            "…/cli.py"
                        </text>
                    </g>

                    <line x1={CARD_X} y1="660" x2="1728" y2="660" stroke={CARD_LINE} stroke-width="1.5" />
                    <g transform={frame.animate(fframes::timeline!(
                        at 6.35, animate Transform::translate(0, 12) => Transform::translate(0, 0), Easing::Spring { mass: 1.0, stiffness: 170.0, damping: 21.0 },
                    ))}
                    opacity={frame.animate(fframes::timeline!(
                        at 6.35 => 6.65, animate 0.0 => 1.0, Easing::EaseOut,
                    ))}>
                        <text x={CARD_X} y="700" font-family={MONO} font-size="28" font-weight="400" fill={CARD_DIM}>
                            "tool result · loop.py:257"
                        </text>
                        <text x={CARD_X} y="740" font-family={MONO} font-size="28" font-weight="500" fill={AMBER_LIT}>
                            "if step == max_steps:"
                        </text>
                    </g>
                </g>

                // ================= session card =================
                <g transform={frame.animate(fframes::timeline!(
                    at 0.24, animate Transform::translate(0, 24) => Transform::translate(0, 0), Easing::Spring { mass: 1.0, stiffness: 170.0, damping: 21.0 },
                ))}
                opacity={frame.animate(fframes::timeline!(
                    at 0.24 => 0.75, animate 0.5 => 1.0, Easing::EaseOut,
                ))}>
                    <rect x={RAIL_X} y="796" width={RAIL_W} height="144" rx="16" fill={CARD} stroke={CARD_LINE} stroke-width="2" />
                    <text x={CARD_X} y="846" font-family={SANS} font-size="28" font-weight="600" fill={CARD_TEXT}>
                        "session"
                    </text>
                    <text x="1424" y="846" font-family={MONO} font-size="28" font-weight="500" fill={AMBER_LIT}>
                        "walkthrough.json"
                    </text>

                    <path d="M2 12 L10 20 L24 4" fill="none" stroke={AMBER_LIT} stroke-width="4"
                        stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="36"
                        transform="translate(1298 882)"
                        stroke-dashoffset={frame.animate(fframes::timeline!(
                            at 10.35 => 10.8, animate 36.0 => 0.0, Easing::EaseOut,
                        ))} />

                    <g font-family={MONO} font-size="28">
                        <g opacity={frame.animate(fframes::timeline!(
                            at 10.3 => 10.6, animate 1.0 => 0.0, Easing::EaseIn,
                        ))}>
                            <text x="1340" y="898" font-weight="400" fill={CARD_DIM}>"not saved yet"</text>
                        </g>
                        <g opacity={frame.animate(fframes::timeline!(
                            at 10.4 => 10.65, animate 0.0 => 1.0, Easing::EaseOut,
                            at 11.45 => 11.7, animate 1.0 => 0.0, Easing::EaseIn,
                        ))}>
                            <text x="1340" y="898" font-weight="400" fill={CARD_TEXT}>"saved after the turn"</text>
                        </g>
                        <g opacity={frame.animate(fframes::timeline!(
                            at 11.55 => 11.85, animate 0.0 => 1.0, Easing::EaseOut,
                        ))}>
                            <text x="1340" y="898" font-weight="500" fill={AMBER_LIT}>"resumed with --continue"</text>
                        </g>
                    </g>
                </g>
            </svg>
        )
    }
}
