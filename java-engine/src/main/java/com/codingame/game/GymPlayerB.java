package com.codingame.game;

import java.io.InputStream;
import java.io.PrintStream;

public class GymPlayerB {
    /**
     * Constructor called by JavaPlayerAgent with piped streams (legacy, unused but
     * kept for compilation safety if any).
     */
    public GymPlayerB(InputStream stdin, PrintStream stdout, PrintStream stderr) {
        GymAgent.run(1, stdin, stdout);
    }

    public static void main(String[] args) {
        GymAgent.run(1, System.in, System.out);
    }
}
