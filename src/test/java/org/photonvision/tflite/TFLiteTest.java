/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

package org.photonvision.tflite;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.photonvision.jni.CombinedRuntimeLoader;
import org.photonvision.tflite.TFLiteJNI.TFLiteResult;
import org.photonvision.tflite.TFLiteJNI.TFLiteSource;

public class TFLiteTest {
    private static final int YOLOV8 = 1;
    private static final int YOLOV11 = 2;
    private static final int MIDAS_V2 = 3;

    private static final String BUS_IMAGE = "src/test/resources/images/bus.jpg";
    private static final Size YOLO_INPUT_SIZE = new Size(640, 640);
    private static final Size MIDAS_INPUT_SIZE = new Size(256, 256);

    private static int platform = TFLiteSource.CPU.value();
    private static boolean librariesLoaded = false;

    @BeforeAll
    public static void loadLibraries() throws IOException {
        CombinedRuntimeLoader.loadLibraries(TFLiteTest.class, Core.NATIVE_LIBRARY_NAME);

        Path localSo = findNativeLibrary();
        Assumptions.assumeTrue(
                localSo != null,
                "Native library not found (run the native build first; looked in cmake_build/lib and"
                        + " cmake-build-debug/lib)");
        System.load(localSo.toAbsolutePath().toString());
        librariesLoaded = true;
    }

    @BeforeEach
    public void useQNN() {
        Assumptions.assumeTrue(librariesLoaded, "Native libraries were not loaded");

        if (System.getProperty("useQNN") != null) {
            platform = TFLiteSource.QNN.value();
            return;
        }

        try (BufferedReader reader = Files.newBufferedReader(Paths.get("/proc/device-tree/model"))) {
            while (true) {
                String value = reader.readLine();
                if (value == null) {
                    return;
                } else if (value.contains("RUBIK")) {
                    platform = TFLiteSource.QNN.value();
                    return;
                }
            }
        } catch (IOException ex) {
            return;
        }
    }

    private static Path findNativeLibrary() {
        Path[] candidates = {
            Path.of("cmake_build", "lib", "libtflite_jni.so"),
            Path.of("cmake-build-debug", "lib", "libtflite_jni.so")
        };
        for (Path candidate : candidates) {
            if (Files.exists(candidate)) {
                return candidate;
            }
        }
        return null;
    }

    private static String modelPath(String modelName) {
        return "src/test/resources/models/" + modelName + ".tflite";
    }

    private static Mat loadImage(String imagePath, Size inputSize) {
        Mat img = Imgcodecs.imread(imagePath);
        if (img.empty()) {
            throw new RuntimeException("Failed to load image: " + imagePath);
        }
        if (img.size().width != inputSize.width || img.size().height != inputSize.height) {
            Mat resized = new Mat();
            Imgproc.resize(img, resized, inputSize);
            img.release();
            return resized;
        }
        return img;
    }

    private static long createDetector(String modelName, int modelVersion) {
        long ptr = TFLiteJNI.create(modelPath(modelName), modelVersion, platform);
        if (ptr == 0) {
            throw new RuntimeException("Failed to create TFLite detector for " + modelName);
        }
        return ptr;
    }

    private TFLiteResult[] runDetection(
            String modelName, String imagePath, int modelVersion, double boxThresh, double nmsThreshold) {
        Mat img = loadImage(imagePath, YOLO_INPUT_SIZE);
        long ptr = createDetector(modelName, modelVersion);
        try {
            return TFLiteJNI.detectObjects(ptr, img.getNativeObjAddr(), boxThresh, nmsThreshold);
        } finally {
            TFLiteJNI.destroy(ptr);
            img.release();
        }
    }

    private Mat runDepth(String modelName, String imagePath, int modelVersion) {
        Mat img = loadImage(imagePath, MIDAS_INPUT_SIZE);
        long ptr = createDetector(modelName, modelVersion);
        try {
            long depthPtr = TFLiteJNI.detectDepth(ptr, img.getNativeObjAddr());
            assertTrue(depthPtr != 0, "detectDepth should return a depth map pointer");
            return new Mat(depthPtr);
        } finally {
            TFLiteJNI.destroy(ptr);
            img.release();
        }
    }

    private boolean isModelQuantized(String modelName, int modelVersion) {
        long ptr = createDetector(modelName, modelVersion);
        try {
            return TFLiteJNI.isQuantized(ptr);
        } finally {
            TFLiteJNI.destroy(ptr);
        }
    }

    public void testModel(
            String modelName, String imagePath, int modelVersion, TFLiteResult[] expectedResults) {
        TFLiteResult[] ret = runDetection(modelName, imagePath, modelVersion, 0.7f, 0.45f);

        System.out.println("Detection results: " + Arrays.toString(ret));
        System.out.println("Expected detection results: " + Arrays.toString(expectedResults));

        // We can't guarantee expected results will be in the same order on every platform so just
        // check the length is the same and check each result is there somewhere
        // We need to tolerance results and check for differing order due to how quantization behaves
        // on different platforms, see these issues:
        // https://github.com/ultralytics/ultralytics/issues/9562
        // https://github.com/tensorflow/tflite-micro/issues/2629
        assertTrue(ret.length == expectedResults.length, "Results should be the same length");

        boolean[] matched = new boolean[ret.length];
        for (TFLiteResult expected : expectedResults) {
            boolean found = false;
            for (int i = 0; i < ret.length; i++) {
                if (!matched[i] && resultMatches(ret[i], expected)) {
                    matched[i] = true;
                    found = true;
                    break;
                }
            }
            assertTrue(found, "Expected result not found: " + expected);
        }

        writeDetectionResults(modelName, imagePath, ret);
    }

    private void writeDetectionResults(String modelName, String imagePath, TFLiteResult[] ret) {
        Mat img = Imgcodecs.imread(imagePath);
        for (TFLiteResult result : ret) {
            System.out.println("Result: " + result);

            Scalar color = new Scalar(0, 255, 0); // Green color is default for bounding box

            if (result.class_id == 0) {
                color = new Scalar(255, 0, 0); // Blue for person
            } else if (result.class_id == 5) {
                color = new Scalar(0, 0, 255); // Red for bus
            }

            Point[] rectPoints = new Point[4];
            result.rect.points(rectPoints);
            for (int j = 0; j < 4; j++) {
                Imgproc.line(img, rectPoints[j], rectPoints[(j + 1) % 4], color, 2, 8);
            }
        }

        String newImagePath =
                imagePath.substring(0, imagePath.lastIndexOf('.')) + modelName + "_with_results.jpg";
        Imgcodecs.imwrite(newImagePath, img);
        System.out.println("Results written to image and saved as " + newImagePath);
        img.release();
    }

    private void writeDepthHeatmap(String modelName, String imagePath, Mat depth) {
        Core.MinMaxLocResult extrema = Core.minMaxLoc(depth);
        Mat normalized = new Mat();
        depth.convertTo(
                normalized,
                CvType.CV_8U,
                255.0 / (extrema.maxVal - extrema.minVal + 1e-8),
                -extrema.minVal * 255.0 / (extrema.maxVal - extrema.minVal + 1e-8));

        Mat color = new Mat();
        Imgproc.applyColorMap(normalized, color, Imgproc.COLORMAP_PLASMA);

        String outputPath =
                imagePath.substring(0, imagePath.lastIndexOf('.')) + modelName + "_with_results.jpg";
        Imgcodecs.imwrite(outputPath, color);
        System.out.println("Depth heatmap written to " + outputPath);

        normalized.release();
        color.release();
    }

    private boolean withinTolerance(double actual, double expected, double tolerance) {
        if (expected == 0) {
            return actual == 0;
        }
        return Math.abs(actual - expected) / Math.abs(expected) <= tolerance;
    }

    private boolean resultMatches(TFLiteResult actual, TFLiteResult expected) {
        if (actual.class_id != expected.class_id) {
            return false;
        }

        double tolerance = 0.15;

        if (!withinTolerance(actual.rect.center.x, expected.rect.center.x, tolerance)) {
            return false;
        }
        if (!withinTolerance(actual.rect.center.y, expected.rect.center.y, tolerance)) {
            return false;
        }
        if (!withinTolerance(actual.rect.size.width, expected.rect.size.width, tolerance)) {
            return false;
        }
        if (!withinTolerance(actual.rect.size.height, expected.rect.size.height, tolerance)) {
            return false;
        }
        if (!withinTolerance(actual.rect.angle, expected.rect.angle, tolerance)) {
            return false;
        }
        if (!withinTolerance(actual.conf, expected.conf, tolerance)) {
            return false;
        }

        return true;
    }

    private void assertResultsContainedIn(
            TFLiteResult[] subset, TFLiteResult[] superset, String message) {
        for (TFLiteResult result : subset) {
            boolean found = false;
            for (TFLiteResult candidate : superset) {
                if (resultMatches(result, candidate)) {
                    found = true;
                    break;
                }
            }
            assertTrue(found, message + result);
        }
    }

    static Stream<Arguments> quantizedModels() {
        return Stream.of(
                Arguments.of("yolov8nCoco", YOLOV8, true),
                Arguments.of("yolov8nCoco_nonquant", YOLOV8, false),
                Arguments.of("yolov11nCoco", YOLOV11, true),
                Arguments.of("yolov11nCoco_nonquant", YOLOV11, false),
                Arguments.of("midas", MIDAS_V2, true));
    }

    @ParameterizedTest
    @MethodSource("quantizedModels")
    public void testModelQuantization(String modelName, int modelVersion, boolean expectedQuantized) {
        assertEquals(
                expectedQuantized,
                isModelQuantized(modelName, modelVersion),
                modelName + (expectedQuantized ? " should be quantized" : " should not be quantized"));
    }

    static Stream<Arguments> yoloDetectionCases() {
        return Stream.of(
                Arguments.of(
                        "yolov8nCoco",
                        YOLOV8,
                        new TFLiteResult[] {
                            new TFLiteResult(206, 235, 274, 509, 0.8782271f, 0, 0.0f),
                            new TFLiteResult(95, 137, 545, 447, 0.84069604f, 5, 0.0f),
                            new TFLiteResult(118, 232, 229, 532, 0.84069604f, 0, 0.0f),
                            new TFLiteResult(483, 222, 562, 522, 0.84069604f, 0, 0.0f),
                        }),
                Arguments.of(
                        "yolov11nCoco",
                        YOLOV11,
                        new TFLiteResult[] {
                            new TFLiteResult(91, 145, 552, 435, 0.9453125f, 5, 0.0f),
                            new TFLiteResult(104, 246, 214, 536, 0.8984375f, 0, 0.0f),
                            new TFLiteResult(221, 233, 281, 504, 0.8515625f, 0, 0.0f),
                            new TFLiteResult(482, 224, 561, 514, 0.8203125f, 0, 0.0f),
                        }));
    }

    @ParameterizedTest
    @MethodSource("yoloDetectionCases")
    public void testYoloDetection(
            String modelName, int modelVersion, TFLiteResult[] expectedResults) {
        testModel(modelName, BUS_IMAGE, modelVersion, expectedResults);
    }

    static Stream<Arguments> yoloModels() {
        return Stream.of(Arguments.of("yolov8nCoco", YOLOV8), Arguments.of("yolov11nCoco", YOLOV11));
    }

    @ParameterizedTest
    @MethodSource("yoloModels")
    public void testYoloConfidenceThresholding(String modelName, int modelVersion) {
        TFLiteResult[] highThreshResults = runDetection(modelName, BUS_IMAGE, modelVersion, 0.99, 0.45);
        assertTrue(
                highThreshResults.length == 0,
                "High confidence threshold (0.99) should filter out all detections");

        TFLiteResult[] midThreshResults = runDetection(modelName, BUS_IMAGE, modelVersion, 0.5, 0.45);
        assertTrue(
                midThreshResults.length > 0, "Mid confidence threshold (0.5) should return some results");

        TFLiteResult[] lowThreshResults = runDetection(modelName, BUS_IMAGE, modelVersion, 0.1, 0.45);
        assertTrue(
                lowThreshResults.length > midThreshResults.length,
                "Low confidence threshold (0.1) should return more detections than mid (0.5)");
    }

    static Stream<Arguments> yoloNmsCases() {
        return Stream.of(
                Arguments.of("yolov8nCoco", YOLOV8, 29, 9, 6, 0.2),
                Arguments.of("yolov11nCoco", YOLOV11, 29, 8, 5, 0.2));
    }

    @ParameterizedTest
    @MethodSource("yoloNmsCases")
    public void testYoloNmsThresholding(
            String modelName,
            int modelVersion,
            int expectedHigh,
            int expectedMid,
            int expectedLow,
            double lowTolerance) {
        TFLiteResult[] highNmsResults = runDetection(modelName, BUS_IMAGE, modelVersion, 0.1, 0.99);
        TFLiteResult[] midNmsResults = runDetection(modelName, BUS_IMAGE, modelVersion, 0.1, 0.75);
        TFLiteResult[] lowNmsResults = runDetection(modelName, BUS_IMAGE, modelVersion, 0.1, 0.45);

        assertTrue(
                withinTolerance(highNmsResults.length, expectedHigh, 0.15),
                "High NMS (0.99) should return ~" + expectedHigh + " detections");
        assertTrue(
                withinTolerance(midNmsResults.length, expectedMid, 0.15),
                "Mid NMS (0.75) should return ~" + expectedMid + " detections");
        assertTrue(
                withinTolerance(lowNmsResults.length, expectedLow, lowTolerance),
                "Low NMS (0.45) should return ~" + expectedLow + " detections");

        assertResultsContainedIn(
                midNmsResults, highNmsResults, "Mid-NMS result should be present in high-NMS results: ");
        assertResultsContainedIn(
                lowNmsResults, midNmsResults, "Low-NMS result should be present in mid-NMS results: ");
    }

    @Test
    public void testMidasDetectDepth() {
        Mat depth = runDepth("midas", BUS_IMAGE, MIDAS_V2);
        try {
            assertTrue(!depth.empty(), "Depth map should not be empty");
            assertEquals(
                    MIDAS_INPUT_SIZE.height, depth.rows(), "Depth map height should match the model");
            assertEquals(MIDAS_INPUT_SIZE.width, depth.cols(), "Depth map width should match the model");
            assertEquals(1, depth.channels(), "Depth map should be single-channel");
            assertEquals(CvType.CV_32F, depth.type(), "Depth map should be dequantized float32");

            Core.MinMaxLocResult extrema = Core.minMaxLoc(depth);
            System.out.printf(
                    "Depth range %.3f .. %.3f (relative, larger is closer)%n",
                    extrema.minVal, extrema.maxVal);
            assertTrue(extrema.maxVal > extrema.minVal, "Depth map should contain variation");
            assertTrue(Double.isFinite(extrema.minVal) && Double.isFinite(extrema.maxVal));
        } finally {
            depth.release();
        }
    }

    @Test
    public void testMidasDetectDepthWritesImage() {
        Mat depth = runDepth("midas", BUS_IMAGE, MIDAS_V2);
        try {
            Core.MinMaxLocResult extrema = Core.minMaxLoc(depth);
            assertTrue(extrema.maxVal > extrema.minVal, "Depth map should contain variation");
            writeDepthHeatmap("midas", BUS_IMAGE, depth);

            String outputPath =
                    BUS_IMAGE.substring(0, BUS_IMAGE.lastIndexOf('.')) + "midas_with_results.jpg";
            assertTrue(Files.exists(Path.of(outputPath)), "Depth visualization should be written");
        } finally {
            depth.release();
        }
    }

    @Test
    public void testDetectDepthRejectsYoloModel() {
        Mat img = loadImage(BUS_IMAGE, YOLO_INPUT_SIZE);
        long ptr = createDetector("yolov8nCoco", YOLOV8);
        try {
            RuntimeException ex =
                    assertThrows(
                            RuntimeException.class, () -> TFLiteJNI.detectDepth(ptr, img.getNativeObjAddr()));
            assertTrue(
                    ex.getMessage().contains("Unsupported depth model"),
                    "YOLO models should be rejected by detectDepth");
        } finally {
            TFLiteJNI.destroy(ptr);
            img.release();
        }
    }

    @Test
    public void testDetectDepthRejectsMismatchedImageSize() {
        Mat img = loadImage(BUS_IMAGE, YOLO_INPUT_SIZE);
        long ptr = createDetector("midas", MIDAS_V2);
        try {
            RuntimeException ex =
                    assertThrows(
                            RuntimeException.class, () -> TFLiteJNI.detectDepth(ptr, img.getNativeObjAddr()));
            assertTrue(
                    ex.getMessage().contains("mismatched dimensions"),
                    "detectDepth should reject images that do not match the model input size");
        } finally {
            TFLiteJNI.destroy(ptr);
            img.release();
        }
    }

    // Helper method to determine if the memory leak test should be enabled
    static boolean isIterationTestEnabled(String param) {
        String iterations = System.getProperty(param);
        if (iterations == null || iterations.trim().isEmpty()) {
            System.out.println(param + " property not set or empty; skipping memory leak test.");
            return false;
        }

        try {
            int numIterations = Integer.parseInt(iterations.trim());
            return numIterations > 0;
        } catch (NumberFormatException e) {
            return false;
        }
    }

    static boolean memLeakEnabled() {
        return isIterationTestEnabled("memLeakTestIterations");
    }

    /**
     * This test will create and destroy a TFLite detector repeatedly to try and cause memory leaks.
     * To find a memory leak, it's necessary to manually watch memory as this test runs, as the test
     * itself does not check memory. It can be enabled by setting the number of iterations, using the
     * system property "memLeakTestIterations".
     */
    @Test
    @org.junit.jupiter.api.condition.EnabledIf("memLeakEnabled")
    public void memLeakFinder() {
        int numRuns = Integer.parseInt(System.getProperty("memLeakTestIterations"));

        System.out.println("Starting memory leak finder test; running for " + numRuns + " iterations");
        for (int i = 0; i < numRuns; i++) {
            if (i % 1000 == 0) {
                System.out.println("Iteration " + i);
            }

            long ptr = createDetector("yolov8nCoco", YOLOV8);
            TFLiteJNI.destroy(ptr);
        }
    }

    static boolean benchmarkEnabled() {
        return isIterationTestEnabled("benchmarkIterations");
    }

    /**
     * This test will run the detect function repeatedly to benchmark performance. It can be enabled
     * by setting the number of iterations, using the system property "benchmarkIterations".
     */
    @Test
    @org.junit.jupiter.api.condition.EnabledIf("benchmarkEnabled")
    public void benchmark() {
        System.out.println("Running benchmark test");
        System.out.println(Core.getBuildInformation());
        System.out.println(Core.OpenCLApiCallError);

        Mat img = loadImage(BUS_IMAGE, YOLO_INPUT_SIZE);
        System.out.println("Image loaded: " + img.size() + " " + img.type());

        long ptr = createDetector("yolov8nCoco", YOLOV8);

        int numRuns = Integer.parseInt(System.getProperty("benchmarkIterations"));
        System.out.println("Starting benchmark; running for " + numRuns + " iterations");

        long startTime = System.nanoTime();

        for (int i = 0; i < numRuns; i++) {
            TFLiteJNI.detectObjects(ptr, img.getNativeObjAddr(), 0.5f, 0.45f);
        }

        long endTime = System.nanoTime();
        long duration = endTime - startTime; // Duration in nanoseconds
        double avgDurationMs = (duration / 1_000_000.0) / numRuns; // Average duration in milliseconds

        System.out.printf(
                "Benchmark complete. Average detection time: %.2f ms over %d runs.%n",
                avgDurationMs, numRuns);

        TFLiteJNI.destroy(ptr);
        img.release();
    }
}
