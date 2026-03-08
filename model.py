import torch
import torch.nn.functional as F

class Predictor:
    """
    Класс для предсказания следующей буквы имени или генерации целого имени
    с использованием обученной нейросетевой модели с эмбеддингами.
    """

    def __init__(self, model_path: str):
        """
        Загружает обученную модель из файла.

        Args:
            model_path (str): путь к файлу с сохранёнными параметрами.
        """
        checkpoint = torch.load(model_path, map_location='cpu')

        # параметры сети
        self.C = checkpoint['C']          # матрица эмбеддингов (27, emb_dim)
        self.W1 = checkpoint['W1']        # веса первого слоя (input_size, hidden)
        self.b1 = checkpoint['b1']        # bias первого слоя (hidden,)
        self.W2 = checkpoint['W2']        # веса второго слоя (hidden, 27)
        self.b2 = checkpoint['b2']        # bias второго слоя (27,)

        # отображения символ <-> индекс
        self.stoi = checkpoint['stoi']    # словарь {символ: индекс}
        self.itos = checkpoint['itos']    # словарь {индекс: символ}
        self.block_size = checkpoint['block_size']   # длина контекста

        # отключаем вычисление градиентов – модель используется только для инференса
        for param in [self.C, self.W1, self.b1, self.W2, self.b2]:
            param.requires_grad_(False)

    def forward(self, context_indices):
        """
        Прямой проход модели.

        Args:
            context_indices (torch.Tensor): тензор формы (batch, block_size)
                                             с индексами предыдущих символов.

        Returns:
            torch.Tensor: логиты для следующего символа, форма (batch, 27).
        """
        emb = self.C[context_indices]                     # (batch, block_size, emb_dim)
        emb_flat = emb.view(emb.size(0), -1)              # (batch, input_size)
        h = torch.tanh(emb_flat @ self.W1 + self.b1)      # (batch, hidden)
        logits = h @ self.W2 + self.b2                    # (batch, 27)
        return logits

    def predict(self, context_str: str) -> str:
        """
        По заданному контексту (строка из предыдущих букв) предсказывает
        наиболее вероятную следующую букву.

        Контекст дополняется слева символами '.' (индекс 0) до длины block_size.

        Args:
            context_str (str): строка с уже написанной частью имени
                               (может быть короче block_size).

        Returns:
            str: предсказанный следующий символ.
        """
        # преобразуем строку в индексы, неизвестные символы заменяем на '.' (0)
        indices = [self.stoi.get(ch, 0) for ch in context_str]

        # дополнение слева точками до нужной длины
        if len(indices) < self.block_size:
            indices = [0] * (self.block_size - len(indices)) + indices
        else:
            indices = indices[-self.block_size:]

        # добавляем batch-измерение
        context_tensor = torch.tensor([indices])          # (1, block_size)
        logits = self.forward(context_tensor)             # (1, 27)
        probs = F.softmax(logits, dim=1)                  # (1, 27)
        next_idx = torch.argmax(probs, dim=1).item()      # индекс с макс. вероятностью
        return self.itos[next_idx]

    def generate_with_steps(self, temperature: float = 1.0, seed: int = None):
        """
        Генерирует имя целиком, возвращая также пошаговую информацию.

        Args:
            temperature (float): температура для softmax (чем выше, тем более случайный выбор).
            seed (int, optional): зерно для воспроизводимости генерации.

        Returns:
            tuple: (имя, список шагов)
                имя (str): сгенерированное имя (без завершающей точки).
                steps (list): список словарей с ключами:
                    - 'step': номер шага (int)
                    - 'context': строка контекста на этом шаге (буквы)
                    - 'chosen': выбранная буква (str)
                    - 'probability': вероятность выбранной буквы (float)
        """
        if seed is not None:
            torch.manual_seed(seed)

        context = [0] * self.block_size   # начальный контекст из точек
        name = []
        steps = []

        step_num = 0
        while True:
            context_tensor = torch.tensor([context])      # (1, block_size)
            logits = self.forward(context_tensor)         # (1, 27)
            logits = logits / temperature                  # масштабируем температуру
            probs = F.softmax(logits, dim=1).squeeze()     # (27,)

            # семплируем следующую букву
            next_idx = torch.multinomial(probs, num_samples=1).item()
            prob_chosen = probs[next_idx].item()

            # контекст в виде строки (без служебных точек, только видимые символы)
            context_str = ''.join(self.itos[i] for i in context if i != 0)

            steps.append({
                'step': step_num,
                'context': context_str,
                'chosen': self.itos[next_idx],
                'probability': prob_chosen
            })

            if next_idx == 0:                              # встретили точку – конец имени
                break

            name.append(self.itos[next_idx])
            context = context[1:] + [next_idx]            # сдвигаем окно
            step_num += 1

        return ''.join(name), steps

    # для обратной совместимости оставляем старый метод
    def generate_name(self, seed: int = None) -> str:
        name, _ = self.generate_with_steps(temperature=1.0, seed=seed)
        return name