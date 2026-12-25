/*
 * MujoLab -- native launcher for "MujoLab.app".
 *
 * A normal Mach-O bundle executable (not a shell script), so Finder shows the
 * app icon and name, no Terminal window appears, and the app keeps a single
 * Dock entry. It resolves the project directory at run time, redirects output
 * to <project>/logs/desktop_app.log and exec's the project interpreter:
 *
 *     <project>/.venv/bin/python -m app.desktop_app
 *
 * Project lookup order (first hit wins):
 *   1. env MUJOLAB_PROJECT_ROOT (or legacy ROBOTERA_PROJECT_ROOT) -- explicit override
 *   2. $HOME/.config/mujolab/project_root -- saved pointer written by build_app.py --install
 *   3. the bundle's ancestors, up to 4 levels -- bundle still inside the project
 *   4. $HOME/MujoLab or $HOME/mujolab -- standard clone locations
 *
 * On failure every attempt is written to the log and the app exits non-zero
 * instead of failing silently.
 *
 * Before exec'ing it stops whatever the previous launch left behind: the PID in
 * <project>/logs/desktop_app.pid gets SIGTERM (then SIGKILL after 1.5 s), so a
 * rebuilt bundle always takes port 8765 and shows the new frontend.
 */

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define APP_NAME "MujoLab"
#define DEFAULT_SUBDIR_PRIMARY "MujoLab"
#define DEFAULT_SUBDIR_LOWER "mujolab"
#define MAX_CANDIDATES 5
/*: How long a previous copy gets to exit after SIGTERM before SIGKILL. */
#define STALE_TERM_TIMEOUT_MS 1500
#define STALE_POLL_INTERVAL_US 50000

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static int is_project_root(const char *dir) {
    char probe[PATH_MAX];
    snprintf(probe, sizeof(probe), "%s/run_sim.py", dir);
    return file_exists(probe);
}

/* Directory containing the running executable, without the bundle prefix. */
static void executable_dir(char *out, size_t out_size) {
    char buf[PATH_MAX];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) != 0) {
        out[0] = '\0';
        return;
    }
    char real[PATH_MAX];
    if (realpath(buf, real) == NULL) {
        snprintf(real, sizeof(real), "%s", buf);
    }
    char *slash = strrchr(real, '/');
    if (slash != NULL) {
        *slash = '\0';
    }
    snprintf(out, out_size, "%s", real);
}

/* Strip "/Contents/MacOS" from the executable directory to get the bundle. */
static void bundle_dir(const char *exe_dir, char *out, size_t out_size) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof(tmp), "%s", exe_dir);
    for (int i = 0; i < 2; i++) {
        char *slash = strrchr(tmp, '/');
        if (slash == NULL) {
            out[0] = '\0';
            return;
        }
        *slash = '\0';
    }
    snprintf(out, out_size, "%s", tmp);
}

static int read_saved_project_root(const char *home, char *out, size_t out_size) {
    if (home == NULL || home[0] == '\0') {
        return 0;
    }
    char cfg_path[PATH_MAX];
    int n = snprintf(cfg_path, sizeof(cfg_path), "%s/.config/mujolab/project_root", home);
    if (n <= 0 || (size_t)n >= sizeof(cfg_path)) {
        return 0;
    }
    FILE *fp = fopen(cfg_path, "r");
    if (fp == NULL) {
        return 0;
    }
    char line[PATH_MAX];
    if (fgets(line, sizeof(line), fp) == NULL) {
        fclose(fp);
        return 0;
    }
    fclose(fp);

    char *start = line;
    while (*start != '\0' && isspace((unsigned char)*start)) {
        start++;
    }
    size_t len = strlen(start);
    while (len > 0 && isspace((unsigned char)start[len - 1])) {
        start[--len] = '\0';
    }
    if (start[0] == '\0' || !is_project_root(start)) {
        return 0;
    }
    char resolved[PATH_MAX];
    snprintf(out, out_size, "%s",
             realpath(start, resolved) ? resolved : start);
    return 1;
}

static int find_project_root(char *out, size_t out_size) {
    char exe_dir[PATH_MAX];
    char bundle[PATH_MAX];
    char candidate[PATH_MAX];

    const char *env_root = getenv("MUJOLAB_PROJECT_ROOT");
    if (env_root == NULL || env_root[0] == '\0') {
        env_root = getenv("ROBOTERA_PROJECT_ROOT");
    }
    const char *home = getenv("HOME");

    /* 1. explicit override */
    if (env_root != NULL && env_root[0] != '\0' && is_project_root(env_root)) {
        char resolved[PATH_MAX];
        snprintf(out, out_size, "%s",
                 realpath(env_root, resolved) ? resolved : env_root);
        return 1;
    }
    /* 2. saved config pointer written by scripts/build_app.py --install */
    if (read_saved_project_root(home, candidate, sizeof(candidate))) {
        snprintf(out, out_size, "%s", candidate);
        return 1;
    }
    /* 3. bundle still inside the project directory: walk up from the bundle
     *    (1..4 levels) instead of assuming one fixed depth. */
    executable_dir(exe_dir, sizeof(exe_dir));
    bundle_dir(exe_dir, bundle, sizeof(bundle));
    if (bundle[0] != '\0') {
        char probe[PATH_MAX];
        snprintf(probe, sizeof(probe), "%s", bundle);
        for (int depth = 0; depth < 4; depth++) {
            char *slash = strrchr(probe, '/');
            if (slash == NULL) {
                break;
            }
            *slash = '\0';
            if (probe[0] == '\0' || is_project_root(probe)) {
                if (probe[0] != '\0') {
                    char resolved[PATH_MAX];
                    snprintf(out, out_size, "%s",
                             realpath(probe, resolved) ? resolved : probe);
                    return 1;
                }
                break;
            }
        }
    }
    /* 4. bundle moved elsewhere: fall back to standard clone locations */
    if (home != NULL && home[0] != '\0') {
        const char *fallbacks[] = {DEFAULT_SUBDIR_PRIMARY, DEFAULT_SUBDIR_LOWER, NULL};
        for (int i = 0; fallbacks[i] != NULL; ++i) {
            snprintf(candidate, sizeof(candidate), "%s/%s", home, fallbacks[i]);
            if (is_project_root(candidate)) {
                snprintf(out, out_size, "%s", candidate);
                return 1;
            }
        }
    }
    return 0;
}

static int open_log(const char *root) {
    char logdir[PATH_MAX];
    char logpath[PATH_MAX];
    snprintf(logdir, sizeof(logdir), "%s/logs", root);
    mkdir(logdir, 0755);
    snprintf(logpath, sizeof(logpath), "%s/logs/desktop_app.log", root);
    int fd = open(logpath, O_WRONLY | O_CREAT | O_APPEND, 0644);
    return fd;
}

static void note(int fd, const char *fmt, const char *a, const char *b) {
    char line[PATH_MAX * 2];
    int n = snprintf(line, sizeof(line), fmt, a, b);
    if (n > 0 && fd >= 0) {
        ssize_t ignored = write(fd, line, (size_t)n);
        (void)ignored;
    }
}

static void note_raw(int fd, const char *text) {
    if (fd >= 0 && text != NULL) {
        ssize_t ignored = write(fd, text, strlen(text));
        (void)ignored;
    }
}

/*: PID recorded by the previous start, or -1 when the file is absent/garbage. */
static pid_t read_pid_file(const char *root) {
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/logs/desktop_app.pid", root);
    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        return -1;
    }
    long value = -1;
    if (fscanf(fp, "%ld", &value) != 1) {
        value = -1;
    }
    fclose(fp);
    if (value <= 0 || value > INT_MAX) {
        return -1;
    }
    return (pid_t)value;
}

static int pid_is_alive(pid_t pid) {
    if (pid <= 0) {
        return 0;
    }
    if (kill(pid, 0) == 0) {
        return 1;
    }
    return errno == EPERM; /* exists, owned by someone else */
}

static int wait_for_exit(pid_t pid, int timeout_ms) {
    int waited = 0;
    while (waited < timeout_ms) {
        if (!pid_is_alive(pid)) {
            return 1;
        }
        usleep(STALE_POLL_INTERVAL_US);
        waited += STALE_POLL_INTERVAL_US / 1000;
    }
    return !pid_is_alive(pid);
}

/*
 * A previous launch keeps 127.0.0.1:8765 *and* its WKWebView window, so without
 * this the newly built .app would never be the window the user sees (that is
 * exactly how a 14:12 process kept serving the pre-互动仿真台 UI at 15:53).
 * The interpreter writes logs/desktop_app.pid on every start, so the launcher
 * stops it here before exec'ing the new one.
 */
static void terminate_stale_instance(const char *root, int fd) {
    pid_t pid = read_pid_file(root);
    char msg[PATH_MAX];

    if (pid <= 0) {
        note_raw(fd, "[launcher] 无旧进程 PID 记录，直接启动\n");
        return;
    }
    if (pid == getpid()) {
        return;
    }
    if (!pid_is_alive(pid)) {
        snprintf(msg, sizeof(msg), "[launcher] 旧进程 PID %ld 已退出，无需接管\n", (long)pid);
        note_raw(fd, msg);
        return;
    }

    snprintf(msg, sizeof(msg), "[launcher] 发现旧版 desktop_app PID %ld，发送 SIGTERM\n", (long)pid);
    note_raw(fd, msg);
    if (kill(pid, SIGTERM) != 0 && errno != ESRCH) {
        snprintf(msg, sizeof(msg), "[launcher] SIGTERM 失败: %s\n", strerror(errno));
        note_raw(fd, msg);
    }
    if (wait_for_exit(pid, STALE_TERM_TIMEOUT_MS)) {
        note_raw(fd, "[launcher] 旧进程已退出\n");
        return;
    }

    snprintf(msg, sizeof(msg), "[launcher] PID %ld 未在 %d ms 内退出，发送 SIGKILL\n",
             (long)pid, STALE_TERM_TIMEOUT_MS);
    note_raw(fd, msg);
    if (kill(pid, SIGKILL) != 0 && errno != ESRCH) {
        snprintf(msg, sizeof(msg), "[launcher] SIGKILL 失败: %s\n", strerror(errno));
        note_raw(fd, msg);
    }
    if (wait_for_exit(pid, 500)) {
        note_raw(fd, "[launcher] 旧进程已强制退出\n");
    } else {
        note_raw(fd, "[launcher] 警告：旧进程仍存活，端口可能被占用\n");
    }
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;
    char root[PATH_MAX];
    int fd = -1;

    if (!find_project_root(root, sizeof(root))) {
        /* Nowhere to log into: report on stderr, which `open` discards. */
        fprintf(stderr, APP_NAME ": 未找到项目目录 run_sim.py\n");
        return 2;
    }

    fd = open_log(root);
    note(fd, "[launcher] project root = %s\n", root, "");
    if (fd >= 0) {
        dup2(fd, STDOUT_FILENO);
        dup2(fd, STDERR_FILENO);
        close(fd);
        fd = STDOUT_FILENO;
    }

    /* Stop the previous copy before starting this one: it holds port 8765 and
     * its own window, so leaving it alive hides the freshly built frontend. */
    terminate_stale_instance(root, fd);

    if (chdir(root) != 0) {
        note(fd, "[launcher] 无法进入项目目录 %s: %s\n", root, strerror(errno));
        return 4;
    }

    char python[PATH_MAX];
    snprintf(python, sizeof(python), "%s/.venv/bin/python", root);
    if (!file_exists(python)) {
        note(fd, "[launcher] 缺少虚拟环境解释器 %s，尝试启动首次环境部署向导\n", python, "");
        char bootstrap[PATH_MAX];
        snprintf(bootstrap, sizeof(bootstrap), "%s/scripts/bootstrap.py", root);
        const char *sys_py_candidates[] = {
            "/opt/homebrew/bin/python3.12",
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3.12",
            "/usr/local/bin/python3",
            "/usr/bin/python3",
            NULL,
        };
        const char *sys_py = NULL;
        for (int i = 0; sys_py_candidates[i] != NULL; ++i) {
            if (file_exists(sys_py_candidates[i])) {
                sys_py = sys_py_candidates[i];
                break;
            }
        }
        if (sys_py != NULL && file_exists(bootstrap)) {
            char *const setup_argv[] = {
                (char *)sys_py,
                bootstrap,
                "--serve-setup",
                "--open-browser",
                NULL,
            };
            note(fd, "[launcher] starting bootstrap wizard: %s %s\n", sys_py, bootstrap);
            execv(sys_py, setup_argv);
            note(fd, "[launcher] bootstrap execv 失败: %s\n", strerror(errno), "");
        }
        return 3;
    }

    /* A Finder-launched app gets a minimal PATH; include the venv bin, user
     * ~/.local/bin (e.g. colab CLI), and standard macOS tool directories. */
    char venv_bin[PATH_MAX];
    snprintf(venv_bin, sizeof(venv_bin), "%s/.venv/bin", root);
    char local_bin[PATH_MAX];
    const char *home = getenv("HOME");
    if (home != NULL && home[0] != '\0') {
        snprintf(local_bin, sizeof(local_bin), "%s/.local/bin", home);
    } else {
        local_bin[0] = '\0';
    }
    const char *old_path = getenv("PATH");
    size_t path_len = strlen(venv_bin) + strlen(local_bin) + (old_path ? strlen(old_path) : 0) + 128;
    char *new_path = (char *)malloc(path_len);
    if (new_path != NULL) {
        if (local_bin[0] != '\0') {
            snprintf(new_path, path_len,
                     "%s:%s:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:%s",
                     venv_bin, local_bin, old_path ? old_path : "");
        } else {
            snprintf(new_path, path_len,
                     "%s:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:%s",
                     venv_bin, old_path ? old_path : "");
        }
        setenv("PATH", new_path, 1);
        free(new_path);
    }
    setenv("PYTHONUNBUFFERED", "1", 1);
    setenv("MPLCONFIGDIR", "/tmp/mujolab-matplotlib", 1);
    setenv("MUJOLAB_PROJECT_ROOT", root, 1);
    if (getenv("PYTHONHOME") != NULL) {
        unsetenv("PYTHONHOME"); /* a foreign PYTHONHOME breaks the venv interpreter */
    }

    char *const child_argv[] = {python, "-m", "app.desktop_app", NULL};
    /* Written before exec so a hang inside the interpreter still leaves a
     * trace: the last line in the log is the intent, not a missing start. */
    note(fd, "[launcher] starting %s -m app.desktop_app (log ends here if the "
             "interpreter never reaches its own logs/desktop_app.log line)\n", python, "");
    execv(python, child_argv);
    note(fd, "[launcher] execv 失败: %s (%s)\n", strerror(errno), python);
    return 5;
}
