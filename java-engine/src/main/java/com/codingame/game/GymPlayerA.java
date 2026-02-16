package com.codingame.game;

import java.io.InputStream;
import java.io.PrintStream;

public class GymPlayerA {
    /**
     * Constructor called by JavaPlayerAgent with piped streams.
     * The SDK passes the agent thread's private stdin/stdout/stderr.
     */
    public GymPlayerA(InputStream stdin, PrintStream stdout, PrintStream stderr) {
        GymAgent.run(0, stdin, stdout);
    }

    public static void main(String[] args) {
        GymAgent.run(0, System.in, System.out);
    }
}
