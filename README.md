# AutoRace 2026 в Gazebo

Автопилот ведёт robocar по карте учебной трассы и публикует команды в `/cmd_vel`. Пройденное расстояние берётся из колёсной одометрии `/odom`, курс из `/imu`. Камера `/camera/image_raw` определяет зелёный сигнал. Лидар `/scan` определяет расстановку блоков, занятое место и освобождение проезда под шлагбаумом.

Судья работает отдельным процессом. Он выставляет условия попытки и читает фактическую позу модели в Gazebo. Контакты и пересечения границ оцениваются по геометрии корпуса, препятствий, точек контакта колёс и разметки. [Регламент AutoRace 2026](https://ros.lms.ci.nsu.ru/project/autorace-2026)

## Подготовка

Проверенная среда — Ubuntu 24.04, ROS 2 Jazzy и Gazebo Harmonic 8.15.0. Нужны рабочий графический сеанс, ROS 2 с Gazebo и ROS–Gazebo Bridge, `colcon`, `rosdep`, Python с NumPy, protobuf и Python-привязками Gazebo Transport и Messages из того же комплекта Gazebo.

Собери симулятор в отдельном воркспейсе. Если он уже собран на указанном SHA, используй его путь через `AUTORACE_WORKSPACE`.

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/autorace_ws/src
git clone --branch competition --single-branch https://github.com/virusapex/my_robot.git ~/autorace_ws/src/my_robot
git -C ~/autorace_ws/src/my_robot switch --detach 6422b6f069e86c0125b67d6358e99c36fb731168
cd ~/autorace_ws
rosdep install --from-paths src --ignore-src -r -i -y
colcon build --symlink-install
```

Из каталога командного репозитория проверь зависимости судьи:

```bash
./run_environment.sh python3 -c 'import numpy, rclpy; from gz.transport import Node; from gz.msgs.pose_v_pb2 import Pose_V'
```

Скрипты используют `~/autorace_ws` по умолчанию. При необходимости задай `AUTORACE_WORKSPACE` и `AUTORACE_ROS_SETUP` в обоих терминалах.

## Один заезд

Из каталога командного репозитория запусти Gazebo в первом терминале:

```bash
./run_environment.sh
```

Во втором запусти судью и автопилот:

```bash
./run_trial.sh left right "$HOME/autorace_ws/runtime/left-right.json" 2026
```

Первый аргумент задаёт сторону первого блока, второй задаёт **занятое** парковочное место. Возле JSON сохраняются CSV с траекторией и два журнала. Перед следующим заездом перезапусти Gazebo, чтобы вернуть ровер на старт.

## Четыре расстановки

Из графического терминала, когда отдельный заезд завершён:

```bash
./run_matrix.sh "$HOME/autorace_ws/runtime/matrix"
```

Скрипт сам запускает и останавливает Gazebo для каждой расстановки. По умолчанию матрица использует домен ROS 84 и отдельную секцию Gazebo Transport. Домен можно изменить через `AUTORACE_MATRIX_ROS_DOMAIN_ID`. Для нестандартной установки `AUTORACE_RUNNER` позволяет указать обёртку, которая принимает команду и аргументы и сохраняет значения `ROS_DOMAIN_ID` и `GZ_PARTITION`.

## Проверенный результат

В [results](results/) сохранены четыре протокола с полными кругами на 50/50. Время круга составило 130,279–130,968 секунды симуляции. Судья зафиксировал ноль выходов колёс за разметку и ноль геометрических пересечений с препятствиями.
