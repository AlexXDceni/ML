#pragma once

#include <queue>
#include <algorithm>
#include "raylib.h"


inline Color GetWeightColor(double val, double max_val = 1.0) {
    float norm = std::clamp((float)(val / max_val), -1.0f, 1.0f);
    float t = (norm + 1.0f) * 0.5f; 

    unsigned char r = (unsigned char)((1.0f - t) * 255);
    unsigned char g = (unsigned char)(t * 255);
    unsigned char b = 0;

    return Color{ r, g, b, 255 };
}
inline Color GetActivationColor(double val) {
    float norm = std::clamp((float)val, 0.0f, 1.0f);

    unsigned char intensity = (unsigned char)(norm * 255);
    
    unsigned char r = (unsigned char)(30 * (1.0f - norm));
    unsigned char g = (unsigned char)(30 + norm * 225);
    unsigned char b = (unsigned char)(30 + norm * 225);

    return Color{ r, g, b, 255 };
}


void visualize_neural_net(int x, int y, int width, int height, NeuralNetwork &nn) {
    DrawRectangle(x, y, width, height, GetColor(0x181818FF)); 
    DrawRectangleLines(x, y, width, height, GRAY);        

    float paddingw = x + width * 0.1f;
    float paddingh = y + height * 0.1f;
    float usable_width = width * 0.8f;
    float usable_height = height * 0.8f;
    int node_radius = 6;

    std::vector<NeuralNetwork::Layer*> layers;
    layers.push_back(&nn.input);
    for (size_t i = 0; i < nn.hidden.size(); i++) {
        layers.push_back(&nn.hidden[i]);
    }
    layers.push_back(&nn.output);

    int total_layers = layers.size();
    float wsize_between_nodes = (total_layers > 1) ? (usable_width / (total_layers - 1)) : 0.0f;

    std::vector<std::vector<Vector2>> all_positions(total_layers);

    for (int l = 0; l < total_layers; l++) {
        int count = layers[l]->num_neurons;
        float step = (count > 1) ? (usable_height / (count - 1)) : 0.0f;
        float layer_x = paddingw + l * wsize_between_nodes;

        for (int i = 0; i < count; i++) {
            float node_y = (count == 1) ? (paddingh + usable_height / 2.0f) : (paddingh + i * step);
            all_positions[l].push_back({ layer_x, node_y });
        }
    }

    for (int l = 0; l < total_layers - 1; l++) {
        NeuralNetwork::Layer* current_layer = layers[l];
        int curr_count = current_layer->num_neurons;
        int next_count = current_layer->num_next_layer_neurons;

        for (int i = 0; i < curr_count; i++) {
            for (int j = 0; j < next_count; j++) {
                
                double weight_val = current_layer->weights[i * next_count + j];

                Color line_color = ColorAlpha(GetWeightColor(weight_val, 2.0), std::clamp((float)std::abs(weight_val), 0.2f, 1.0f));
                float thickness = 1.0f + std::abs((float)weight_val) * 1.5f;

                DrawLineEx(all_positions[l][i], all_positions[l + 1][j], thickness, line_color);
            }
        }
    }

    for (int l = 0; l < total_layers; l++) {
        NeuralNetwork::Layer* current_layer = layers[l];

        for (int i = 0; i < current_layer->num_neurons; i++) {
            
            double act_val = current_layer->values[i];
            Color node_color = GetActivationColor(act_val);

            Vector2 pos = all_positions[l][i];

            DrawCircleV(pos, node_radius + 1.5f, BLACK);

            DrawCircleV(pos, node_radius, node_color);

            if (act_val > 0.8) {
                DrawCircleLines(pos.x, pos.y, node_radius + 2.5f, ColorAlpha(node_color, 0.25f));
            }
        }
    }
}

void DrawAIErrorGraph(int graphX, int graphY, int graphWidth, int graphHeight, int MAX_GRAPH_POINTS, queue<double> &cost_history) {

    DrawRectangle(graphX, graphY, graphWidth, graphHeight, ColorAlpha(DARKGRAY, 0.6f));


    if (cost_history.size() < 2) return;
        std::queue<double> temp_queue = cost_history;
        std::vector<double> points;
        points.reserve(temp_queue.size()); // Optimizare alocare memorie

        while (!temp_queue.empty()) {
            points.push_back(temp_queue.front());
            temp_queue.pop();
        }

        // Desenarea liniilor pe baza vectorului temporar
        for (size_t i = 1; i < points.size(); ++i) {
            float x1 = graphX + ((float)(i - 1) / MAX_GRAPH_POINTS) * graphWidth;
            float x2 = graphX + ((float)i / MAX_GRAPH_POINTS) * graphWidth;

            float y1 = (graphY + graphHeight) - (points[i - 1] * (graphHeight - 30)) - 10;
            float y2 = (graphY + graphHeight) - (points[i] * (graphHeight - 30)) - 10;

            if (y1 < graphY + 25) y1 = graphY + 25;
            if (y2 < graphY + 25) y2 = graphY + 25;

            DrawLineV({x1, y1}, {x2, y2}, RED);
        }

    std::string costText = "Cost: " + std::to_string(cost_history.back()).substr(0, 6);
    DrawText(costText.c_str(), graphX + graphWidth - 100, graphY + 10, 12, GREEN);
}
