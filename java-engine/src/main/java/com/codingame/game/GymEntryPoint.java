package com.codingame.game;

import py4j.GatewayServer;
import com.codingame.gameengine.runner.MultiplayerGameRunner;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Comparator;
import java.util.stream.Stream;

public class GymEntryPoint {

    private MultiplayerGameRunner gameRunner;
    private Thread gameThread;

    public GymEntryPoint() {
        Bridge.startServer();
    }

    public void reset() {
        // Wait for previous game to finish before resetting
        waitForGameEnd();
        Bridge.reset();
    }

    /**
     * Block until the previous game thread has finished.
     * This prevents overlapping agent processes.
     */
    private void waitForGameEnd() {
        if (gameThread != null && gameThread.isAlive()) {
            try {
                gameThread.join(5000); // Wait up to 5 seconds
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
    }

    private void cleanupRendererDir() {
        Path dir = Paths.get("/tmp/codingame");
        if (Files.exists(dir)) {
            try (Stream<Path> walk = Files.walk(dir)) {
                walk.sorted(Comparator.reverseOrder())
                        .map(Path::toFile)
                        .forEach(File::delete);
                System.out.println("Cleaned up /tmp/codingame");
            } catch (IOException e) {
                System.err.println("Failed to clean up /tmp/codingame: " + e.getMessage());
            }
        }
    }

    public void startRunner() {
        // Start the game runner in a separate thread because gameRunner.start() blocks
        gameThread = new Thread(() -> {
            try {
                // Cleanup renderer directory to prevent FileAlreadyExistsException
                cleanupRendererDir();

                // Create a NEW runner for each game session
                this.gameRunner = new MultiplayerGameRunner();

                // Use CommandLinePlayerAgent to run agents as separate processes
                // This ensures standard I/O streams are used without global state conflicts
                String classpath = System.getProperty("java.class.path");
                System.out.println("GymEntryPoint Configured Classpath: " + classpath);

                // Use the wrapper script for robust execution and logging
                // Assumed location:
                // /home/lucien/Workspace/Personal/gym-codingame/java-engine/run_agent_wrapper.sh
                String wrapper = "/home/lucien/Workspace/Personal/gym-codingame/java-engine/run_agent_wrapper.sh";

                // Remove quotes around classpath because Runtime.exec/ProcessBuilder splits by
                // space
                // and treats quotes as literal characters if not handled by a shell
                String cmdA = wrapper + " " + classpath + " com.codingame.game.GymPlayerA 0";
                String cmdB = wrapper + " " + classpath + " com.codingame.game.GymPlayerB 1";

                System.out.println("Agent A Command Internal: " + cmdA);
                System.out.println("Agent B Command Internal: " + cmdB);

                // Add agents using the wrapper script
                gameRunner.addAgent(cmdA, "Player1", "avatar1.png");
                gameRunner.addAgent(cmdB, "Player2", "avatar2.png");

                // Explicitly set league level to ensure consistent behavior
                gameRunner.setLeagueLevel(1);

                try {
                    gameRunner.start();
                } catch (UnsupportedOperationException e) {
                    // Suppress Thread.stop() error from JavaPlayerAgent.destroy() on Java 21+
                }
                System.out.println("Game Runner finished.");
            } catch (Exception e) {
                e.printStackTrace();
            } finally {
                System.out.println("GymEntryPoint: Game Thread Ending. Signaling Bridge.");
                Bridge.finishGame();
            }
        });
        gameThread.start();
    }

    // Gateway methods for Python

    public void submitAction(int agentIndex, String action) {
        new Bridge().submitAction(agentIndex, action);
    }

    public String getObservation(int agentIndex) {
        return new Bridge().getObservation(agentIndex);
    }

    public static void main(String[] args) {
        GymEntryPoint entryPoint = new GymEntryPoint();
        // Start the gateway server on port 25336 to avoid conflicts
        GatewayServer server = new GatewayServer(entryPoint, 25336);
        server.start();
        System.out.println("GymEntryPoint Gateway Server Started...");

        // We don't start the runner here. Python calls startRunner().
    }
}
