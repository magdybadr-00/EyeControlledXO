import main
from voice import PHRASES, VoiceCommands, command_from_result


def result(text, confidence=0.95):
    return {
        "text": text,
        "result": [{"word": word, "conf": confidence} for word in text.split()]
    }


def test_spoken_phrases_map_to_commands():
    assert command_from_result(result("repeat")) == "restart"
    assert command_from_result(result("play again")) == "restart"
    assert command_from_result(result("exit")) == "quit"
    assert command_from_result(result("continue")) == "resume"
    assert command_from_result(result("medium")) == "medium"


def test_unclear_or_unknown_speech_is_ignored():
    assert command_from_result(result("quit", confidence=0.3)) is None
    assert command_from_result(result("[unk]")) is None
    assert command_from_result({"text": ""}) is None


def test_voice_commands_press_the_matching_keys():
    no_key = 255
    assert main.voice_to_key("restart", False, no_key) == ord("r")
    assert main.voice_to_key("quit", False, no_key) == ord("q")
    assert main.voice_to_key("center", False, no_key) == ord("c")
    assert main.voice_to_key(None, False, ord("r")) == ord("r")


def test_pause_and_resume_only_toggle_in_their_direction():
    no_key = 255
    assert main.voice_to_key("pause", False, no_key) == ord("p")
    assert main.voice_to_key("pause", True, no_key) == no_key
    assert main.voice_to_key("resume", True, no_key) == ord("p")
    assert main.voice_to_key("resume", False, no_key) == no_key


def test_every_command_is_handled_somewhere():
    handled = set(main.VOICE_KEYS) | {"pause", "resume", "head", "eyes"} | set(main.DIFFICULTY_OPTIONS)
    assert set(PHRASES.values()) == handled


def test_disabled_voice_never_listens():
    voice = VoiceCommands(enabled=False)
    assert voice.thread is None
    assert voice.poll() is None
    voice.close()
