//go:build !darwin && !linux

package main

import (
	"errors"
	"os"
)

type rawTerminal struct{}

func enableRaw(file *os.File) (*rawTerminal, error) {
	return nil, errors.New("raw terminal TUI is supported on macOS and Linux")
}

func (r *rawTerminal) restore() error {
	return nil
}

func terminalSize(file *os.File) (int, int) {
	return 80, 24
}
