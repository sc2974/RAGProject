import { defineStore } from 'pinia';
import axios from 'axios';
import { apiConfig } from '../config/api';

const getCsrfToken = () => {
  const cookieValue = document.cookie
    .split('; ')
    .find((row) => row.startsWith('csrftoken='))
    ?.split('=')[1];
  return cookieValue || '';
};

const getErrorMessage = (error, fallback) => {
  const data = error?.response?.data;
  if (!data) return fallback;
  if (typeof data.detail === 'string') return data.detail;
  if (Array.isArray(data.detail)) return data.detail[0] || fallback;
  if (data.detail?.non_field_errors?.[0]) return data.detail.non_field_errors[0];
  if (data.non_field_errors?.[0]) return data.non_field_errors[0];
  if (typeof data.message === 'string') return data.message;
  return fallback;
};

export const useUserStore = defineStore('user', {
  state: () => ({
    userInfo: null,
    token: '',
    isLogin: false,
    userBio: '这是我的个人简介',
  }),

  getters: {
    getUserInfo: (state) => state.userInfo,
    getToken: (state) => state.token,
    getLoginStatus: (state) => state.isLogin,
    getUserBio: (state) => state.userInfo?.bio || state.userBio,
  },

  actions: {
    async login(userData) {
      try {
        const response = await axios.post(
          apiConfig.endpoints.login,
          {
            username: userData.username,
            password: userData.password,
          },
          {
            headers: {
              'X-CSRFTOKEN': getCsrfToken(),
              'Content-Type': 'application/json',
            },
          },
        );

        if (response.status !== 200 || !response.data?.token) {
          return {
            success: false,
            message: response.data?.detail || '登录失败',
          };
        }

        const token = response.data.token;
        const userInfo = response.data.user || null;

        localStorage.setItem('jwt_token', token);
        this.userInfo = userInfo;
        this.token = token;
        this.isLogin = true;

        return {
          success: true,
          message: response.data.message || '登录成功',
        };
      } catch (error) {
        console.error('登录请求失败:', error);
        return {
          success: false,
          message: getErrorMessage(error, '登录请求失败，请稍后再试'),
        };
      }
    },

    async logout() {
      try {
        const token = localStorage.getItem('jwt_token') || this.token;
        if (token) {
          await axios.post(
            apiConfig.endpoints.logout,
            {},
            {
              headers: {
                Authorization: `Bearer ${token}`,
                'X-CSRFTOKEN': getCsrfToken(),
              },
            },
          );
        }
      } catch (error) {
        console.error('注销请求失败:', error);
      } finally {
        this.userInfo = null;
        this.token = '';
        this.isLogin = false;
        localStorage.removeItem('jwt_token');
      }
    },

    async getUserInfoDetail() {
      try {
        const token = localStorage.getItem('jwt_token') || this.token;
        if (!token) {
          return { success: false, message: '未登录' };
        }

        const response = await axios.get(apiConfig.endpoints.profile, {
          headers: {
            Authorization: `Bearer ${token}`,
            'X-CSRFTOKEN': getCsrfToken(),
          },
        });

        if (response.status !== 200) {
          return {
            success: false,
            message: response.data?.detail || '获取用户信息失败',
          };
        }

        this.userInfo = response.data?.data || response.data?.user || response.data;

        return {
          success: true,
          message: response.data?.message || '获取用户信息成功',
          data: this.userInfo,
        };
      } catch (error) {
        console.error('获取用户信息请求失败:', error);
        return {
          success: false,
          message: getErrorMessage(error, '获取用户信息请求失败，请稍后再试'),
        };
      }
    },

    async updateUserInfo(userData) {
      try {
        const token = localStorage.getItem('jwt_token') || this.token;
        if (!token) {
          return { success: false, message: '未登录' };
        }

        const response = await axios.put('/user/update/', userData, {
          headers: {
            Authorization: `Bearer ${token}`,
            'X-CSRFTOKEN': getCsrfToken(),
            'Content-Type': 'application/json',
          },
        });

        if (response.status !== 200) {
          return {
            success: false,
            message: response.data?.detail || '更新用户信息失败',
          };
        }

        this.userInfo = response.data.user || this.userInfo;

        if (response.data.token) {
          this.token = response.data.token;
          localStorage.setItem('jwt_token', response.data.token);
        }

        return {
          success: true,
          message: response.data.message || '更新成功',
        };
      } catch (error) {
        console.error('更新用户信息请求失败:', error);
        return {
          success: false,
          message: getErrorMessage(error, '更新用户信息请求失败，请稍后再试'),
        };
      }
    },

    async updatePassword(oldPassword, newPassword) {
      try {
        const token = localStorage.getItem('jwt_token') || this.token;
        if (!token) {
          return { success: false, message: '未登录' };
        }

        const response = await axios.post(
          '/user/change_password/',
          {
            old_password: oldPassword,
            new_password: newPassword,
          },
          {
            headers: {
              Authorization: `Bearer ${token}`,
              'X-CSRFTOKEN': getCsrfToken(),
              'Content-Type': 'application/json',
            },
          },
        );

        if (response.status !== 200) {
          return {
            success: false,
            message: response.data?.detail || '更新密码失败',
          };
        }

        return {
          success: true,
          message: response.data?.message || '密码更新成功',
        };
      } catch (error) {
        console.error('更新密码请求失败:', error);
        return {
          success: false,
          message: getErrorMessage(error, '更新密码请求失败，请稍后再试'),
        };
      }
    },

    async register(userData) {
      try {
        const response = await axios.post(
          '/user/register/',
          {
            username: userData.username,
            email: userData.email,
            telephone: userData.telephone || '',
            password: userData.password,
            confirm_password: userData.confirm_password,
          },
          {
            headers: {
              'X-CSRFTOKEN': getCsrfToken(),
              'Content-Type': 'application/json',
            },
          },
        );

        if (response.data?.status !== 201 || !response.data?.token) {
          return {
            success: false,
            message: response.data?.message || '注册失败',
          };
        }

        const token = response.data.token;
        const userInfo = response.data.user;

        localStorage.setItem('jwt_token', token);
        this.userInfo = userInfo;
        this.token = token;
        this.isLogin = true;

        return {
          success: true,
          message: response.data.message || '注册成功',
        };
      } catch (error) {
        console.error('注册请求失败:', error);
        return {
          success: false,
          message: getErrorMessage(error, '注册请求失败，请稍后再试'),
        };
      }
    },
  },
});