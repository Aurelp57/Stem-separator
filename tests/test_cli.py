import soundfile as sf

from stem_separator.cli import main


def test_cli_separates_files(tiny_model, song, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(
        [
            str(song),
            "-o",
            str(out),
            "-d",
            "cpu",
            "--stems",
            "drums,bass",
            "--without",
            "piano",
            "--bit-depth",
            "16",
        ]
    )
    assert code == 0
    folder = out / "My Song"
    assert sorted(p.name for p in folder.iterdir()) == [
        "Backing (no Piano).wav",
        "Bass.wav",
        "Drums.wav",
    ]
    assert sf.info(str(folder / "Drums.wav")).subtype == "PCM_16"
    assert "3 files" in capsys.readouterr().out


def test_cli_flat_layout(tiny_model, song, tmp_path):
    assert main([str(song), "-o", str(tmp_path), "--flat", "--stems", "vocals", "-q"]) == 0
    assert (tmp_path / "My Song - Vocals.wav").is_file()


def test_cli_reports_bad_files_and_continues(tiny_model, song, tmp_path, capsys):
    missing = tmp_path / "missing.wav"
    code = main([str(missing), str(song), "-o", str(tmp_path / "out"), "-q"])
    assert code == 1
    assert "missing.wav" in capsys.readouterr().err
    assert (tmp_path / "out" / "My Song" / "Drums.wav").is_file()


def test_cli_rejects_unknown_stem(song, capsys):
    try:
        main([str(song), "-m", "htdemucs", "--without", "piano"])
    except SystemExit as exit_:
        assert exit_.code == 2
    assert "unknown stem" in capsys.readouterr().err


def test_cli_lists(capsys):
    assert main(["--list-models"]) == 0
    assert "htdemucs_6s (default)" in capsys.readouterr().out
    assert main(["--list-devices"]) == 0
    assert "cpu" in capsys.readouterr().out
