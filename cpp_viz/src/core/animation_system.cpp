#include "animation_system.h"
#include <algorithm>
#include <cmath>
#include <iomanip>

float EasingFunction::apply(EasingType type, float t) {
    // Clamp t to [0, 1]
    t = std::max(0.0f, std::min(1.0f, t));
    
    switch (type) {
        case EasingType::Linear:
            return t;
        case EasingType::EaseIn:
            return t * t;
        case EasingType::EaseOut:
            return t * (2.0f - t);
        case EasingType::EaseInOut:
            return t < 0.5f ? 2.0f * t * t : -1.0f + (4.0f - 2.0f * t) * t;
        case EasingType::EaseInQuad:
            return easeInQuad(t);
        case EasingType::EaseOutQuad:
            return easeOutQuad(t);
        case EasingType::EaseInOutQuad:
            return easeInOutQuad(t);
        case EasingType::EaseInCubic:
            return easeInCubic(t);
        case EasingType::EaseOutCubic:
            return easeOutCubic(t);
        case EasingType::EaseInOutCubic:
            return easeInOutCubic(t);
        case EasingType::Spring:
            return spring(t);
        case EasingType::Bounce:
            return bounce(t);
        case EasingType::Elastic:
            return elastic(t);
        default:
            return t;
    }
}

float EasingFunction::easeInQuad(float t) {
    return t * t;
}

float EasingFunction::easeOutQuad(float t) {
    return t * (2.0f - t);
}

float EasingFunction::easeInOutQuad(float t) {
    return t < 0.5f ? 2.0f * t * t : -1.0f + (4.0f - 2.0f * t) * t;
}

float EasingFunction::easeInCubic(float t) {
    return t * t * t;
}

float EasingFunction::easeOutCubic(float t) {
    float f = t - 1.0f;
    return f * f * f + 1.0f;
}

float EasingFunction::easeInOutCubic(float t) {
    return t < 0.5f
        ? 4.0f * t * t * t
        : 1.0f + (t - 1.0f) * (2.0f * (t - 1.0f)) * (2.0f * (t - 1.0f));
}

float EasingFunction::spring(float t) {
    // Spring-like easing
    return 1.0f - std::cos(t * 3.14159f * 2.5f) * std::exp(-t * 3.0f);
}

float EasingFunction::bounce(float t) {
    if (t < 1.0f / 2.75f) {
        return 7.5625f * t * t;
    } else if (t < 2.0f / 2.75f) {
        float f = t - 1.5f / 2.75f;
        return 7.5625f * f * f + 0.75f;
    } else if (t < 2.5f / 2.75f) {
        float f = t - 2.25f / 2.75f;
        return 7.5625f * f * f + 0.9375f;
    } else {
        float f = t - 2.625f / 2.75f;
        return 7.5625f * f * f + 0.984375f;
    }
}

float EasingFunction::elastic(float t) {
    if (t == 0.0f || t == 1.0f) {
        return t;
    }
    float p = 0.3f;
    float s = p / 4.0f;
    return std::pow(2.0f, -10.0f * t) * std::sin((t - s) * (2.0f * 3.14159f) / p) + 1.0f;
}

// Animation implementation
Animation::Animation(float startValue, float endValue, float duration, EasingType easing)
    : m_startValue(startValue)
    , m_endValue(endValue)
    , m_currentValue(startValue)
    , m_duration(std::max(0.001f, duration))
    , m_elapsedTime(0.0f)
    , m_progress(0.0f)
    , m_easing(easing)
    , m_finished(false)
{
}

void Animation::update(float deltaTime) {
    if (m_finished) {
        return;
    }
    
    m_elapsedTime += deltaTime;
    m_progress = std::min(1.0f, m_elapsedTime / m_duration);
    
    float easedProgress = EasingFunction::apply(m_easing, m_progress);
    m_currentValue = m_startValue + (m_endValue - m_startValue) * easedProgress;
    
    if (m_progress >= 1.0f) {
        m_currentValue = m_endValue;
        m_finished = true;
    }
}

void Animation::reset() {
    m_elapsedTime = 0.0f;
    m_progress = 0.0f;
    m_currentValue = m_startValue;
    m_finished = false;
}

void Animation::finish() {
    m_elapsedTime = m_duration;
    m_progress = 1.0f;
    m_currentValue = m_endValue;
    m_finished = true;
}

// AnimationManager implementation
AnimationManager::AnimationManager()
    : m_nextId(1)
{
}

AnimationManager::~AnimationManager() {
    cancelAll();
}

void AnimationManager::update(float deltaTime) {
    // Update all animations and remove finished ones
    m_animations.erase(
        std::remove_if(m_animations.begin(), m_animations.end(),
            [deltaTime](AnimationEntry& entry) {
                // Update the animation
                if (entry.updateFunc) {
                    entry.updateFunc(deltaTime);
                }
                // Remove if finished
                return entry.isFinishedFunc ? entry.isFinishedFunc() : false;
            }),
        m_animations.end()
    );
}

void AnimationManager::cancelAnimation(int id) {
    m_animations.erase(
        std::remove_if(m_animations.begin(), m_animations.end(),
            [id](const AnimationEntry& entry) {
                return entry.id == id;
            }),
        m_animations.end()
    );
}

void AnimationManager::cancelAll() {
    m_animations.clear();
}

bool AnimationManager::hasActiveAnimations() const {
    return !m_animations.empty();
}

// updateAnimation removed - now handled inline in update() via function pointers

