package com.codingame.game;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.Map;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.LinkedBlockingQueue;

public class Bridge {
    private static final int PORT = 9898;
    private static ServerSocket serverSocket;

    // Queues for Python interface
    private static final Map<Integer, BlockingQueue<String>> observationQueues = new ConcurrentHashMap<>();

    // Writers to send actions to Agents directly (via socket)
    private static final Map<Integer, PrintWriter> agentWriters = new ConcurrentHashMap<>();

    // Start the Socket Server (called by GymEntryPoint)
    public static void startServer() {
        if (serverSocket != null)
            return;

        new Thread(() -> {
            try {
                serverSocket = new ServerSocket(PORT);
                System.out.println("Bridge Server started on port " + PORT);
                while (true) {
                    Socket client = serverSocket.accept();
                    new Thread(new ClientHandler(client)).start();
                }
            } catch (IOException e) {
                e.printStackTrace();
            }
        }).start();
    }

    private static class ClientHandler implements Runnable {
        private final Socket socket;

        ClientHandler(Socket socket) {
            this.socket = socket;
        }

        @Override
        public void run() {
            try {
                BufferedReader in = new BufferedReader(new InputStreamReader(socket.getInputStream()));
                PrintWriter out = new PrintWriter(socket.getOutputStream(), true);

                // Handshake: Agent sends "ID:<index>"
                String line = in.readLine();
                if (line == null || !line.startsWith("ID:")) {
                    socket.close();
                    return;
                }
                int agentIndex = Integer.parseInt(line.split(":")[1].trim());
                System.out.println("Agent " + agentIndex + " connected via Socket.");

                agentWriters.put(agentIndex, out);
                observationQueues.putIfAbsent(agentIndex, new LinkedBlockingQueue<>());

                // Forward observations: Agent sends "OBS:<line>"
                while ((line = in.readLine()) != null) {
                    if (line.startsWith("OBS:")) {
                        observationQueues.get(agentIndex).put(line.substring(4));
                    }
                }
            } catch (Exception e) {
                e.printStackTrace();
            }
        }
    }

    // Called by GymEntryPoint (Python via Py4J) to send action to Agent
    // We send "ACT:<action>" to the agent via socket
    public void submitAction(int agentIndex, String action) {
        PrintWriter writer = agentWriters.get(agentIndex);
        if (writer != null) {
            writer.println("ACT:" + action);
        } else {
            System.err.println("Agent " + agentIndex + " not connected! Cannot submit action.");
        }
    }

    private static volatile boolean isGameOver = false;

    // Reset the bridge for a new game
    public static void reset() {
        isGameOver = false;
        observationQueues.clear();
        agentWriters.clear();
    }

    // Called when the game ends (or crashes) to unblock Python clients
    public static void finishGame(String result) {
        isGameOver = true;
        String msg = (result == null) ? "GAMEOVER" : result;
        // Send a poison pill to all queues so getObservation() doesn't block forever
        for (Integer agentId : observationQueues.keySet()) {
            try {
                // We use a specific string that the Python Env will recognize as "Done"
                observationQueues.get(agentId).offer(msg);
            } catch (Exception e) {
                e.printStackTrace();
            }
        }
    }

    public static void finishGame() {
        finishGame(null);
    }

    // Called by GymEntryPoint (Python via Py4J) to get observation from Agent
    // This blocks until an observation is available in the queue
    public String getObservation(int agentIndex) {
        try {
            observationQueues.putIfAbsent(agentIndex, new LinkedBlockingQueue<>());
            BlockingQueue<String> queue = observationQueues.get(agentIndex);

            // If game is over and queue is empty, return immediate GAMEOVER
            if (isGameOver && queue.isEmpty()) {
                return "GAMEOVER";
            }

            // Otherwise wait. If game ends while waiting, the finishGame() poison pill will
            // wake us up.
            // But to be safe against race condition (check flag -> wait -> finishGame
            // call), we can poll with timeout or just rely on the pill.
            // If we rely on the pill, we must ensure the queue existed when finishGame was
            // called.

            // Better: use poll with timeout loop? Or just check flag after take()?
            // If the queue was created AFTER finishGame, nobody put the pill.
            // So we MUST check isGameOver.

            String obs = queue.poll(100, java.util.concurrent.TimeUnit.MILLISECONDS);
            if (obs == null) {
                if (isGameOver)
                    return "GAMEOVER";
                // If not game over, keep waiting?
                // We can loop.
                return getObservation(agentIndex); // Recursive retry
            }
            return obs;

        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return "GAMEOVER";
        }
    }
}
