import type { Position, Body } from "./types";

const canvas = document.getElementById("simulation") as HTMLCanvasElement;
const context = canvas.getContext("2d");

const generationText = document.getElementById("generation") as HTMLTextAreaElement;
const speedText = document.getElementById("speed") as HTMLTextAreaElement;

const speedUpBtn = document.getElementById("speedUpBtn") as HTMLButtonElement;
const speedDownBtn = document.getElementById("speedDownBtn") as HTMLButtonElement;

if (!context) {
  throw new Error("Could not get 2D canvas")
};

const ctx: CanvasRenderingContext2D = context;

canvas.width = 800;
canvas.height = 600;

function drawCanvas(ctx: CanvasRenderingContext2D): void {
  ctx.fillStyle = "white";
  ctx.fillRect(0,0, canvas.width, canvas.height);
}

drawCanvas(ctx);

generationText.innerText = "Generation: 0"
speedText.innerText = "Speed:1"

const LIFESPAN = 200
const POPULATION_SIZE = 300

class NeuralNetwork {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;

  weightsIH: number[][];
  weightsHO: number[][];

  biasH: number[];
  biasO: number[];

  constructor(inputSize: number, hiddenSize: number, outputSize: number){
    this.inputSize = inputSize
    this.hiddenSize = hiddenSize
    this.outputSize = outputSize

    this.weightsIH = Array.from({ length: hiddenSize }, () => 
      Array.from({length: inputSize}, () => Math.random() * 2 - 1)
    );

    this.weightsHO = Array.from({ length: outputSize }, () =>
      Array.from({ length: hiddenSize }, () => Math.random() * 2 - 1)
    );

    this.biasH = Array.from({ length: hiddenSize }, () => Math.random() * 2 - 1);
    this.biasO = Array.from({ length: outputSize }, () => Math.random() * 2 - 1);
  }

  sigmoid(x: number): number {
    return 1 / (1 + Math.exp(-x))
  }

  feedForward(inputs: number[]): number[] {
    let hidden: number[] = [];
    for (let i = 0; i < this.hiddenSize; i++){
      let total: number = 0;
      for (let j = 0; j < this.inputSize; j++) {
        total +=  inputs[j] * this.weightsIH[i][j];
      }
      total += this.biasH[i]
      hidden.push(this.sigmoid(total))
    }

    let outputs: number[] = [];
    for (let i = 0; i < this.outputSize; i++) {
      let total: number = 0;
      for (let j = 0; j < this.hiddenSize; j++) {
        total += hidden[j] * this.weightsHO[i][j];
      }
      total += this.biasO[i]
      outputs.push(this.sigmoid(total))
    }
    return outputs
  }

  copy(): NeuralNetwork {
    let clone: NeuralNetwork = new NeuralNetwork(
      this.inputSize,
      this.hiddenSize,
      this.outputSize
    );

    clone.weightsIH = this.weightsIH.map(row => [...row]);
    clone.weightsHO = this.weightsHO.map(row => [...row]);
    clone.biasH = [...this.biasH];
    clone.biasO = [...this.biasO];

    return clone
  }
}

class Population {
  agents: Agent[] = [];
  generation: number = 1;

  constructor(size: number) {
    for (let i = 0; i < size; i++) {
      this.agents.push(new Agent())
    }
  }

  update(goal: Goal) {
    this.agents.forEach(agent => {
      agent.update(goal);
    });
  }

  draw(): void {
    this.agents.filter(a => !a.isElite).forEach(a => a.draw());
    this.agents.filter(a => a.isElite).forEach(a => a.draw());
  }

  evaluate(goal: Goal): void {
    let totalFitness: number = 0;

    this.agents.forEach(agent => {
      agent.calculateFitness(goal);
      agent.isElite = false;
      totalFitness += Math.max(agent.fitness, 0);
    })

    if (totalFitness == 0) {
      this.agents.forEach(agent => {
        agent.fitness = 1 / this.agents.length;
      });
      return;
    }

    this.agents.forEach(agent => {
      agent.fitness = Math.max(agent.fitness, 0) / totalFitness;
    })
  }

  selectParent(): Agent {
    let r = Math.random();
    let cumulative = 0;
    for (const agent of this.agents) {
      cumulative += agent.fitness;
      if (r < cumulative) {
        return agent;
      }
    }
    return this.agents[0];
  }

  mutateBrain(brain: NeuralNetwork, mutationRate: number, mutationStrength: number): void {
    for (let i = 0; i < brain.hiddenSize; i++) {
      for (let j = 0; j < brain.inputSize; j++) {
        if (Math.random() < mutationRate) {
          brain.weightsIH[i][j] += (Math.random() * mutationStrength * 2) - mutationStrength;
        }
      }
    }

    for (let i = 0; i < brain.outputSize; i++) {
      for (let j = 0; j < brain.hiddenSize; j++) {
        if (Math.random() < mutationRate) {
          brain.weightsHO[i][j] += (Math.random() * mutationStrength * 2) - mutationStrength;
        }
      }
    }

    for (let i = 0; i < brain.hiddenSize; i++) {
      if (Math.random() < mutationRate) {
        brain.biasH[i] += (Math.random() * mutationStrength * 2) - mutationStrength;
      }
    }

    for (let i = 0; i < brain.outputSize; i++) {
      if (Math.random() < mutationRate) {
        brain.biasO[i] += (Math.random() * mutationStrength * 2) - mutationStrength;
      }
    }
  }

  generateNext(): void {
    let ranked = this.agents.sort((a, b) => b.fitness - a.fitness);
    let newAgents: Agent[] = [];

    let eliteCount: number = Math.max(1, this.agents.length / 50);

    for (let i = 0; i < eliteCount; i++){
      let elite = new Agent();
      elite.brain = ranked[i].brain.copy();
      elite.isElite = true;
      newAgents.push(elite);
    }


    while (newAgents.length < this.agents.length) {
      let parent = this.selectParent();

      let child = new Agent();
      child.brain = parent.brain.copy();

      this.mutateBrain(child.brain, 0.05, 0.5);

      newAgents.push(child);
    }

    this.agents = newAgents;
    this.generation += 1;

    generationText.innerText = `Generation: ${this.generation}`
  }
}

class Agent {
  body: Body;
  position: Position;
  fitness: number;
  finished: boolean;
  isElite: boolean;
  brain: NeuralNetwork;

  constructor() {
    this.body = {width: 20, height: 20, colour: "black"};
    this.position = {x: canvas.width / 2 - 10, y: canvas.height / 2 - 10};

    this.fitness = 0;
    this.finished = false;
    this.isElite = false;
    this.brain = new NeuralNetwork(2, 7, 4);
  }

  calculateFitness(goal: Goal) {
    let dx = this.position.x - goal.position.x;
    let dy = this.position.y - goal.position.y;
    let distance = Math.sqrt(dx ** 2 + dy ** 2)

    this.fitness = 1 / (distance + 1);

    if (this.finished) {
      this.fitness += 5;
    }
  }

  update(goal: Goal): void {
    if (this.finished) {
      return;
    }

    let stepSize: number = 5;

    let dx: number = (goal.position.x - this.position.x) / canvas.width;
    let dy: number = (goal.position.y - this.position.y) / canvas.height;

    let inputs: number[] = [dx, dy];
    let outputs: number[] = this.brain.feedForward(inputs);

    let moveY: number = (outputs[1] - outputs[0]) * stepSize;
    let moveX: number = (outputs[3] - outputs[2]) * stepSize;

    this.position.x += moveX;
    this.position.y += moveY;

    this.position.x = Math.max(0, Math.min(canvas.width - 20, this.position.x));
    this.position.y = Math.max(0, Math.min(canvas.height - 20, this.position.y));

    const reachedGoal =
    this.position.x < goal.position.x + goal.body.width &&
    this.position.x + this.body.width > goal.position.x &&
    this.position.y < goal.position.y + goal.body.height &&
    this.position.y + this.body.height > goal.position.y;

    if (reachedGoal) {
      this.finished = true;
    }
  }

  draw(): void {
    ctx.fillStyle = this.isElite ? "rgba(0, 100, 255, 0.8)" : "rgba(100, 100, 100, 0.3)";
    ctx.fillRect(
      this.position.x,
      this.position.y,
      this.body.width,
      this.body.height
    );
  }
}

class Goal {
  body: Body;
  position: Position;

  constructor() {
    this.body = {width: 20, height: 20, colour: "green"}
    this.position = {x: Math.random() * (canvas.width - 20), y: Math.random() * (canvas.height - 20)}
  }

  randomisePosition(): void {
    this.position = {x: Math.random() * (canvas.width - 20), y: Math.random() * (canvas.height - 20)}
  }

  draw(): void {
    ctx.fillStyle = this.body.colour;
    ctx.fillRect(
      this.position.x,
      this.position.y,
      this.body.width,
      this.body.height
    );
  }
}

let goal: Goal = new Goal();
goal.randomisePosition();

let population: Population = new Population(POPULATION_SIZE);
let frameCount: number = 0;
let speed: number = 1; 

function simulationLoop(): void {
  for (let i = 0; i < Math.floor(speed); i++) {
    updateSimulation();
  }

  renderSimulation();

  requestAnimationFrame(simulationLoop);
}

function updateSimulation(): void {
  population.update(goal);
  frameCount += 1;

  if (frameCount >= LIFESPAN) {
    population.evaluate(goal);
    population.generateNext();
    goal.randomisePosition();
    frameCount = 0;
  }
}

function renderSimulation(): void {
  drawCanvas(ctx);
  population.draw();
  goal.draw();
}

requestAnimationFrame(simulationLoop);

function speedUp(): void {
  speed *= 10;
  speedText.innerText = `Speed:${speed}`
}

function speedDown(): void {
  speed = Math.max(1, speed / 10);
  speedText.innerText = `Speed:${speed}`
}

speedUpBtn?.addEventListener('click', speedUp);
speedDownBtn?.addEventListener('click', speedDown);