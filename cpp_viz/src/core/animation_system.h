#ifndef ANIMATION_SYSTEM_H
#define ANIMATION_SYSTEM_H

#include <QColor>
#include <functional>
#include <vector>
#include <memory>
#include <chrono>
#include <cmath>
#include <map>
#include <algorithm>

/**
 * Easing function types for smooth animations.
 */
enum class EasingType {
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    EaseInQuad,
    EaseOutQuad,
    EaseInOutQuad,
    EaseInCubic,
    EaseOutCubic,
    EaseInOutCubic,
    Spring,
    Bounce,
    Elastic
};

/**
 * Easing function that maps time (0.0 to 1.0) to progress (0.0 to 1.0).
 */
class EasingFunction {
public:
    static float apply(EasingType type, float t);
    
private:
    static float easeInQuad(float t);
    static float easeOutQuad(float t);
    static float easeInOutQuad(float t);
    static float easeInCubic(float t);
    static float easeOutCubic(float t);
    static float easeInOutCubic(float t);
    static float spring(float t);
    static float bounce(float t);
    static float elastic(float t);
};

/**
 * Represents a single animation that interpolates a value over time.
 */
class Animation {
public:
    Animation(float startValue, float endValue, float duration, EasingType easing = EasingType::EaseInOut);
    
    void update(float deltaTime);
    bool isFinished() const { return m_finished; }
    float getCurrentValue() const { return m_currentValue; }
    float getProgress() const { return m_progress; }
    
    void setStartValue(float value) { m_startValue = value; }
    void setEndValue(float value) { m_endValue = value; }
    void setDuration(float duration) { m_duration = duration; }
    void setEasing(EasingType easing) { m_easing = easing; }
    
    void reset();
    void finish(); // Immediately finish the animation
    
private:
    float m_startValue;
    float m_endValue;
    float m_currentValue;
    float m_duration;
    float m_elapsedTime;
    float m_progress;
    EasingType m_easing;
    bool m_finished;
};

/**
 * Property animation that animates a property using a setter function.
 */
template<typename T>
class PropertyAnimation {
public:
    PropertyAnimation(
        T startValue,
        T endValue,
        float duration,
        std::function<void(T)> setter,
        EasingType easing = EasingType::EaseInOut
    )
        : m_animation(startValue, endValue, duration, easing)
        , m_setter(setter)
        , m_startValue(startValue)
        , m_endValue(endValue)
    {
    }
    
    void update(float deltaTime) {
        m_animation.update(deltaTime);
        if (!m_animation.isFinished()) {
            T currentValue = interpolate(m_startValue, m_endValue, m_animation.getProgress());
            m_setter(currentValue);
        }
    }
    
    bool isFinished() const { return m_animation.isFinished(); }
    void reset() { m_animation.reset(); }
    void finish() { m_animation.finish(); }
    
private:
    Animation m_animation;
    std::function<void(T)> m_setter;
    T m_startValue;
    T m_endValue;
    
    T interpolate(T a, T b, float t) {
        return a + (b - a) * t;
    }
};

// Specialization for QColor
template<>
class PropertyAnimation<QColor> {
public:
    PropertyAnimation(
        QColor startValue,
        QColor endValue,
        float duration,
        std::function<void(QColor)> setter,
        EasingType easing = EasingType::EaseInOut
    )
        : m_setter(setter)
        , m_startValue(startValue)
        , m_endValue(endValue)
    {
        m_animations[0] = std::make_unique<Animation>(startValue.redF(), endValue.redF(), duration, easing);
        m_animations[1] = std::make_unique<Animation>(startValue.greenF(), endValue.greenF(), duration, easing);
        m_animations[2] = std::make_unique<Animation>(startValue.blueF(), endValue.blueF(), duration, easing);
        m_animations[3] = std::make_unique<Animation>(startValue.alphaF(), endValue.alphaF(), duration, easing);
    }
    
    void update(float deltaTime) {
        bool allFinished = true;
        for (auto& anim : m_animations) {
            anim->update(deltaTime);
            if (!anim->isFinished()) {
                allFinished = false;
            }
        }
        
        if (!allFinished) {
            QColor current(
                static_cast<int>(m_animations[0]->getCurrentValue() * 255),
                static_cast<int>(m_animations[1]->getCurrentValue() * 255),
                static_cast<int>(m_animations[2]->getCurrentValue() * 255),
                static_cast<int>(m_animations[3]->getCurrentValue() * 255)
            );
            m_setter(current);
        }
    }
    
    bool isFinished() const {
        return m_animations[0]->isFinished();
    }
    
    void reset() {
        for (auto& anim : m_animations) {
            anim->reset();
        }
    }
    
    void finish() {
        for (auto& anim : m_animations) {
            anim->finish();
        }
        m_setter(m_endValue);
    }
    
private:
    std::function<void(QColor)> m_setter;
    QColor m_startValue;
    QColor m_endValue;
    std::unique_ptr<Animation> m_animations[4];
};

/**
 * Manages all active animations and updates them each frame.
 */
class AnimationManager {
public:
    AnimationManager();
    ~AnimationManager();
    
    // Update all animations (call each frame)
    void update(float deltaTime);
    
    // Add animation (returns ID for cancellation)
    template<typename T>
    int addAnimation(
        T startValue,
        T endValue,
        float duration,
        std::function<void(T)> setter,
        EasingType easing = EasingType::EaseInOut
    ) {
        auto anim = std::make_unique<PropertyAnimation<T>>(startValue, endValue, duration, setter, easing);
        int id = m_nextId++;
        m_animations.push_back({id, std::move(anim)});
        return id;
    }
    
    // Cancel animation
    void cancelAnimation(int id);
    
    // Cancel all animations
    void cancelAll();
    
    // Check if any animations are running
    bool hasActiveAnimations() const;
    
private:
    struct AnimationEntry {
        int id;
        void* animationPtr; // Type-erased animation pointer
        std::function<void(void*)> deleterFunc; // Type-erased deleter
        std::function<void(float)> updateFunc; // Type-erased update function
        std::function<bool()> isFinishedFunc; // Type-erased finished check
        
        template<typename T>
        AnimationEntry(int id, std::unique_ptr<PropertyAnimation<T>> anim)
            : id(id)
        {
            // Release ownership and get raw pointer
            PropertyAnimation<T>* rawPtr = anim.release();
            animationPtr = rawPtr;
            
            // Create type-erased deleter
            deleterFunc = [](void* ptr) {
                delete static_cast<PropertyAnimation<T>*>(ptr);
            };
            
            // Create update and finished functions that capture the raw pointer
            updateFunc = [rawPtr](float dt) {
                rawPtr->update(dt);
            };
            
            isFinishedFunc = [rawPtr]() {
                return rawPtr->isFinished();
            };
        }
        
        ~AnimationEntry() {
            if (animationPtr && deleterFunc) {
                deleterFunc(animationPtr);
            }
        }
        
        // Non-copyable, movable
        AnimationEntry(const AnimationEntry&) = delete;
        AnimationEntry& operator=(const AnimationEntry&) = delete;
        AnimationEntry(AnimationEntry&& other) noexcept
            : id(other.id)
            , animationPtr(other.animationPtr)
            , deleterFunc(std::move(other.deleterFunc))
            , updateFunc(std::move(other.updateFunc))
            , isFinishedFunc(std::move(other.isFinishedFunc))
        {
            other.animationPtr = nullptr;
        }
        AnimationEntry& operator=(AnimationEntry&& other) noexcept {
            if (this != &other) {
                if (animationPtr && deleterFunc) {
                    deleterFunc(animationPtr);
                }
                id = other.id;
                animationPtr = other.animationPtr;
                deleterFunc = std::move(other.deleterFunc);
                updateFunc = std::move(other.updateFunc);
                isFinishedFunc = std::move(other.isFinishedFunc);
                other.animationPtr = nullptr;
            }
            return *this;
        }
    };
    
    std::vector<AnimationEntry> m_animations;
    int m_nextId;
};

#endif // ANIMATION_SYSTEM_H

