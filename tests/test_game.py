import random

import main


def test_check_winner_win_and_draw():
    board = ["X", "X", "X", "O", "O", "", "", "", ""]
    assert main.check_winner(board) == ("X", (0, 1, 2))
    assert main.check_winner(["X", "O", "X", "X", "O", "O", "O", "X", "X"]) == ("DRAW", None)


def test_computer_levels_take_winning_moves_and_medium_blocks():
    for level in ("easy", "medium", "hard"):
        board = ["O", "O", "", "X", "X", "", "X", "", ""]
        assert main.computer_move(board, level, random.Random(7)) == 2
        assert board[2] == "O"

    board = ["X", "X", "", "O", "", "", "", "", ""]
    assert main.computer_move(board, "medium", random.Random(1)) == 2


def test_seeded_random_choice_is_reproducible():
    first = ["X", "", "", "", "", "", "", "", ""]
    second = first.copy()
    move_a = main.computer_move(first, "medium", random.Random(42))
    move_b = main.computer_move(second, "medium", random.Random(42))
    assert move_a == move_b
    assert first == second


def test_hard_minimax_cannot_be_forced_to_lose():
    def human_can_force_win(board):
        winner, _ = main.check_winner(board)
        if winner == "X":
            return True
        if winner is not None:
            return False
        for index, value in enumerate(board):
            if value == "":
                child = board.copy()
                child[index] = "X"
                winner, _ = main.check_winner(child)
                if winner == "X":
                    return True
                if winner is None:
                    main.computer_move(child, "hard", random.Random(0))
                    if human_can_force_win(child):
                        return True
        return False

    assert not human_can_force_win([""] * 9)
