package com.codingame.game;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.PrintStream;
import java.io.PrintWriter;
import java.net.Socket;
import java.util.Scanner;

public class GymAgent {
    private static final String HOST = "127.0.0.1";
    private static final int PORT = 9898;

    public static void run(int index, InputStream in, PrintStream out) {
        // Check for debug environment variable
        boolean debug = "true".equalsIgnoreCase(System.getenv("GYM_DEBUG"));

        try (PrintWriter log = new PrintWriter(
                new java.io.FileOutputStream("/tmp/gym_agent_" + index + ".log", true))) {

            if (debug)
                System.err.println("Agent " + index + " started. Connecting to " + HOST + ":" + PORT);
            log.println("Agent " + index + " started. Connecting to " + HOST + ":" + PORT);
            log.flush();

            Socket socket = new Socket(HOST, PORT);
            if (debug)
                System.err.println("Agent " + index + " Connected.");
            log.println("Connected.");
            log.flush();

            PrintWriter socketOut = new PrintWriter(socket.getOutputStream(), true);
            BufferedReader socketIn = new BufferedReader(new InputStreamReader(socket.getInputStream()));

            // Handshake
            socketOut.println("ID:" + index);
            log.println("in.class = " + in.getClass().getName() + ", available = " + in.available());
            log.flush();

            // Thread to read from Game Engine (stdin) and send to Bridge (Socket)
            Thread reader = new Thread("StdinReader-" + index) {
                public void run() {
                    try (BufferedReader reader = new BufferedReader(new InputStreamReader(in))) {
                        if (debug)
                            System.err.println("Agent " + index + " Stdin Reader started.");
                        log.println("Stdin Reader started. Waiting for input... (in.class=" + in.getClass().getName()
                                + ")");
                        log.flush();
                        String line;
                        while ((line = reader.readLine()) != null) {
                            if (debug)
                                System.err.println("Agent " + index + " Read from stdin: " + line);
                            log.println("Read from stdin: " + line);
                            log.flush();
                            socketOut.println("OBS:" + line);
                            if (debug)
                                System.err.println("Agent " + index + " Sent to socket: OBS:" + line);
                            log.println("Sent to socket: OBS:" + line);
                            log.flush();
                        }
                        if (debug)
                            System.err.println("Agent " + index + " Stdin Reader finished.");
                        log.println("Stdin Reader loop finished based on readLine() returning null.");
                        log.flush();
                    } catch (Exception e) {
                        if (debug)
                            System.err.println("Agent " + index + " Stdin Reader Exception: " + e.getMessage());
                        log.println("Stdin Reader Exception: " + e.getMessage());
                        e.printStackTrace(log);
                        log.flush();
                    }
                }
            };
            reader.start();

            // Main Thread: Read from Bridge (Socket) and send to Game Engine (stdout)
            String line;
            while ((line = socketIn.readLine()) != null) {
                if (line.startsWith("ACT:")) {
                    String action = line.substring(4);
                    if (debug)
                        System.err.println("Agent " + index + " Received from socket: ACT:" + action);
                    out.println(action);
                    out.flush();
                    if (debug)
                        System.err.println("Agent " + index + " Sent to stdout: " + action);
                }
            }
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
